"""Offline checks at the Maa host boundary. Never call a real controller."""

from __future__ import annotations

import sys
import json
from types import SimpleNamespace as Obj
from threading import Event
from dataclasses import replace

import pytest

from agent.exam_tracker import shadow, worker, observe_exam
from agent.live_decision.exam_loop import ExamResult, ExamReobserved, ExamSettlement
from agent.live_decision.idol_road_native import NativeChoice, ChoiceReceipt, NativeTowerSession
from agent.live_decision.idol_road_runtime import TowerFrame
from agent.live_decision.live_core.maa_exam import MaaExam
from agent.live_decision.high_score.contracts import CardRef, PlanType, ActionKind, GameAction


def _bridge(profile="produce-008"):
    hand = (CardRef("copy-B", "7"), CardRef("copy-A", "7"))
    jobs = []
    # Equal names, different instances and non-contiguous bottle slots.
    frame = TowerFrame("view-1", 9, "vocal", 100, 34, 7, ("7", "7"), ((0, "14"), (3, "14")), (0, 1))
    request = Obj(
        snapshot_id=frame.frame_id,
        state=Obj(score=100, deck=Obj(hand=hand)),
        card_slots=(("copy-B", 1), ("copy-A", 0)),
        drink_slots=frame.drinks,
        plan_type=PlanType.LOGIC,
    )
    exam = dict(produce=profile, step="AUDITION_MID1", idol="idol", plan=2, turn=1, limit=9, permil=[900, 800, 700], types=[2] * 9)
    rows = [
        dict(guid=guid, id=cid, tmp_upgrade=0, support_upgrades=[])
        for guid, cid in (
            ("copy-B", "X"),
            ("copy-A", "X"),
            ("draw-z", "Y"),
            ("draw-a", "Y"),
        )
    ]
    raw = dict(status={"effects": []}, cards=rows, zones={"hand": [0, 1], "deck": [2, 3]}, seed=123)

    def card_spec(card, _):
        return dict(id=card["id"], u=0)

    def encode(raw, exam, legal, **kwargs):
        zones = {k: [card_spec(raw["cards"][i], None) for i in raw["zones"].get(k, ())] for k in ("hand", "deck", "grave", "lost", "hold")}
        # #679 emits the complete v2 view itself. This fixture has no effects.
        assert raw["status"]["effects"] == []
        return dict(
            v="uiobs.v2", ench=[], timers=[], costs=[], pcount=[], played=[],
            exam=exam.copy(),
            num=dict(score=99, stamina=29, block=1, max_stamina=34, plays=0, playable=1),
            legal=list(map(list, legal)),
            status=[],
            stance=[None, 0],
            drinks=["b", "b"],
            **zones,
        )

    device = Obj(
        drinks=["b", "b"],
        zone=lambda _: [card.instance_id for card in hand],
        export_json=lambda: json.dumps(raw),
        legal_actions=lambda: [("play", 0), ("play", 1), ("drink", 1), ("end",)],
    )
    rules = Obj(uiobs=Obj(from_engine=encode, card_spec=card_spec, _sort_key=lambda c: c["id"]), drink_forms={"14": "b"})
    native = NativeTowerSession.__new__(NativeTowerSession)
    native.exam, native.native, native.rules, native.choice_receipts = exam, device, rules, []
    host = Obj(
        native_session=native,
        live_screen=Obj(observation=frame, drinks={slot: {"drink_id": cid} for slot, cid in frame.drinks}),
        position_owner="owner",
        loadout=Obj(overview=Obj(layer=20)),
        card_confirmation=None,
        opening_panel=dict(permil={"Vo": 900, "Da": 800, "Vi": 700}, turn_types=["Vo"]),
        click=lambda point, **kwargs: jobs.append(point) or len(jobs),
    )

    def legal(current):
        return tuple(a for a in native.legal_actions(current, host.live_screen.observation) if a.card_instance_id != "copy-A")

    def consume(*args):
        box.pending_action = None

    def finish(_, action, score):
        box.final_score = score
        consume()

    box = Obj(request=request, pending_action=None, finish_on_observed_result=finish, observe_transition=consume, reobserve_unsubmitted=consume)
    hiro = Obj(DESELECT_TAP=(90, 90), SKIP_BUTTON=Obj(center=(300, 700)))
    bridge = MaaExam(hiro, host, box, legal)
    bridge.recognize = lambda image: Obj(screen=host.live_screen)
    return bridge, jobs


def _tap(bridge, action, point=(15, 20)):
    bridge.box.pending_action = action
    bridge.executing = True
    bridge.tap(*point)
    bridge.executing = False


def _accept(bridge, value):
    bridge.feedback = Obj(read=lambda image: value)
    assert bridge.observe(None)


@pytest.fixture
def captured(monkeypatch):
    prefixes = []
    monkeypatch.setenv("GKH_EXAM_TRACKER", "shadow")
    monkeypatch.setattr(shadow, "submit", prefixes.append)
    return prefixes


@pytest.mark.parametrize("profile", ["tower", "produce-007", "produce-008"])
def test_read_action_reobserve_choice_and_terminal_score(profile, captured):
    bridge, jobs = _bridge(profile)
    box, host = bridge.box, bridge.host
    native = host.native_session
    original = bridge.legal
    label = {"tower": "tower", "produce-007": "qualify-1", "produce-008": "r1"}[profile]
    with observe_exam(bridge, label, None):
        play, drink, end = bridge.legal(box.request)
        assert captured[-1].error is None
        assert play == GameAction(ActionKind.PLAY_CARD, "copy-B", source_slot=1)
        assert drink == GameAction(ActionKind.USE_DRINK, drink_id="14", source_slot=3)
        first = captured[0].request(None, None)
        assert first["initial"]["exam"]["types"] == [1] + [None] * 8
        assert first["initial"]["num"]["score"] == 100
        assert first["initial"]["legal"] == [["play", 0], ["drink", 1], ["end"]]
        assert native.exam["types"] == [2] * 9
        assert "seed" not in json.dumps(first)
        if profile != "tower":
            source = first["binding"]["handoff"]["frames"][0]
            assert source["zones"]["deck"] == ["draw-a", "draw-z"]
            assert source["hand_slots"] == [1, 0] and source["drink_slots"] == [0, 3]
            assert set(source["observed"]) == {"turn", "permil", "hand", "drinks"}
        _tap(bridge, play)
        assert captured[0].expired.is_set()
        _accept(bridge, ExamReobserved(box.request))
        host.live_screen.observation = replace(host.live_screen.observation, frame_id="retry", score=101)
        bridge.legal(box.request)
        assert not captured[-1].actions
        assert captured[0].request(None, None) == first
        _tap(bridge, drink)
        bridge.tap(30, 40, phase="drink-use")
        menu = NativeChoice("choose", 1, 0, 1, 1, tuple(reversed(box.request.state.deck.hand)), ("hand",) * 2)
        receipt = ChoiceReceipt("choose", ((0, "copy-B"),), "menu", 83, None if profile == "tower" else "owner")
        native.record_choice(menu, receipt)
        assert native.choice_receipts == [receipt]
        _accept(bridge, Obj())
        assert not captured[-1].actions
        host.live_screen.observation = replace(host.live_screen.observation, frame_id="dealt", score=123)
        bridge.legal(box.request)
        assert captured[-1].actions == (dict(kind="drink", owner="owner", job_id=3, source_slot=3, drink_id="b", frame_id="retry"),)
        _tap(bridge, play)
        _accept(bridge, ExamResult(1, 4567))
    assert bridge.legal is original and bridge.tracker is native.tracker is None
    assert box.final_score == captured[-1].score == 4567
    assert jobs == [(15, 20), (15, 20), (30, 40), (15, 20)]
    final = captured[-1]
    wire = final.request(None, None)
    assert wire["events"][0]["actions"] == [["drink", 1], ["select", [1]]]
    assert wire["events"][1] == dict(actions=[["play", 0]], after={"result_score": 4567})
    assert final.actions[-1]["instance_id"] == "copy-B"
    assert final.selections[0][0]["receipt"]["job_id"] == 83
    assert wire["binding"]["receipts"] == [["owner", 3], ["owner", 4]]
    assert final.exam.stage == ("20" if profile == "tower" else label)


@pytest.mark.parametrize("profile,mode", [("tower", ""), ("produce-008", "on"), ("produce-001", "shadow"), ("produce-004", "shadow")])
def test_default_and_other_modes_do_not_attach(profile, mode, captured, monkeypatch):
    bridge, _ = _bridge(profile)
    monkeypatch.setenv("GKH_EXAM_TRACKER", mode)
    original = bridge.legal
    with observe_exam(bridge, "exam", None):
        assert bridge.legal is original and bridge.tracker is None
        assert len(bridge.legal(bridge.box.request)) == 3
    assert not captured


@pytest.mark.parametrize("profile,node,label", [
    ("produce-007", "ProduceHifTrackerSettings", "qualify-2"),
    ("produce-008", "ProduceHifTrackerSettings", "r1"),
    ("tower", "IdolRoadTrackerSettings", "tower-20"),
])
def test_task_override_reaches_the_worker_without_changing_the_policy_or_jobs(profile, node, label, captured, monkeypatch):
    lines, requests, results = [], [], []
    monkeypatch.setitem(sys.modules, "agent.utils", Obj(logger=Obj(info=lines.append)))
    monkeypatch.setattr(worker, "_write", results.append)
    survey = worker.Worker()
    monkeypatch.setattr(survey, "evaluate", lambda _: dict(status="closed", mode="verify", candidates=1,
                                                          verified_before_result=True, observed_minus_model=0))
    runs = []
    for on in (False, True, False):
        # An explicit task setting wins over the CLI environment on this task only.
        monkeypatch.setenv("GKH_EXAM_TRACKER", "" if on else "shadow")
        bridge, jobs = _bridge(profile)
        bridge.host.context = Obj(get_node_data=lambda name: requests.append(name) or {"attach": {"shadow": on}})
        with observe_exam(bridge, label, None):
            assert (bridge.tracker is not None) == on
            action = bridge.legal(bridge.box.request)[0]
            _tap(bridge, action)
            _accept(bridge, ExamResult(1, 517))
        runs.append((action, jobs, bridge.settlement))
    assert requests == [node] * 3
    assert runs[0] == runs[1] == runs[2]
    assert len(lines) == 1 and len(captured) == 2
    assert captured[0].progress is captured[1].progress
    survey.submit(captured[-1])
    if (thread := survey.thread) is not None:
        thread.join(5)
    assert survey.thread is None
    assert len(lines) == 2 and "候选 1 个" in lines[1] and "仅供参考" in lines[1]
    assert results[0]["observed_score"] == 517 and "progress" not in results[0]


def test_missing_task_node_keeps_the_environment_only_tracker_silent(captured, monkeypatch):
    lines = []
    monkeypatch.setitem(sys.modules, "agent.utils", Obj(logger=Obj(info=lines.append)))
    bridge, _ = _bridge()
    bridge.host.context = Obj(get_node_data=lambda _: None)
    with observe_exam(bridge, "r1", None):
        bridge.legal(bridge.box.request)
    assert captured[0].progress is None and not lines


@pytest.mark.parametrize("fault", ["node", "logger"])
def test_broken_task_setting_or_console_does_not_stop_dispatch(fault, captured, monkeypatch):
    monkeypatch.delenv("GKH_EXAM_TRACKER", raising=False)
    monkeypatch.setitem(sys.modules, "agent.utils", Obj(logger=Obj(info=lambda _: 1 / 0)))
    bridge, jobs = _bridge()
    bridge.host.context = Obj(get_node_data=lambda _: 1 / 0 if fault == "node" else {"attach": {"shadow": True}})
    with observe_exam(bridge, "r2", None):
        _tap(bridge, bridge.legal(bridge.box.request)[0])
        _accept(bridge, ExamResult(1, 229))
    assert bool(captured) == (fault == "logger")
    assert jobs == [(15, 20)] and bridge.settlement.score == 229


@pytest.mark.parametrize("case", ["observer", "submit", "missing-job", "reused-job"])
def test_diagnostic_failure_cannot_cancel_or_repeat_host_input(case, captured, monkeypatch):
    bridge, jobs = _bridge()
    if case == "observer":
        bridge.host.native_session.native.export_json = lambda: "invalid"
    if case == "submit":
        monkeypatch.setattr(shadow, "submit", lambda _: 1 / 0)
    if case in ("missing-job", "reused-job"):
        bridge.host.click = lambda point, **kwargs: jobs.append(point) or (None if case == "missing-job" else 1)
    with observe_exam(bridge, "r1", None):
        for result in (Obj(), ExamResult(2, 287)):
            action = bridge.legal(bridge.box.request)[0]
            _tap(bridge, action)
            _accept(bridge, result)
    assert jobs == [(15, 20), (15, 20)] and bridge.settlement.score == 287
    if case != "submit":
        assert captured[-1].error and captured[-1].replay is None and captured[-1].score == 287


def test_resume_and_result_without_input_are_not_an_opening_or_completed_play(captured):
    bridge, jobs = _bridge()
    bridge.host.native_session.from_checkpoint = True
    with observe_exam(bridge, "r1", None):
        bridge.legal(bridge.box.request)
        assert captured[-1].opening == {"missing": ["opening_before_resume"]}
        bridge.settlement = ExamSettlement(2, 101, 100)
    assert not jobs and captured[-1].score == 101 and captured[-1].error == "result_without_action"
    with observe_exam(bridge, "r1", None):
        assert bridge.tracker.exam.attempt != captured[-1].exam.attempt


def test_restored_prompt_before_first_view_cannot_credit_an_old_job(captured):
    bridge, jobs = _bridge()
    bridge.resumed_panel = {"confirmed": True}
    bridge.action_taps = 1
    bridge.box.pending_action = GameAction(ActionKind.USE_DRINK, drink_id="14", source_slot=3)
    with observe_exam(bridge, "r1", None):
        bridge.tap(30, 40, phase="dialog-confirm")
        bridge.tracker.notice("choice", None, None)
        _accept(bridge, Obj())
        assert not captured and bridge.tracker.failed is None
        _tap(bridge, bridge.legal(bridge.box.request)[0])
        _accept(bridge, ExamResult(2, 312))
    assert captured[0].opening["missing"] == ["opening_before_resume"]
    assert captured[-1].request(None, None)["binding"]["receipts"] == [["owner", 2]]
    assert captured[-1].selections == {} and len(jobs) == 2


def test_rebound_before_tap_preserves_intent_and_actual_slot_without_mutating_previous_read(captured):
    from agent.live_decision.live_core.ports import NativePort

    bridge, jobs = _bridge()
    host = bridge.host
    host.log = lambda _: None
    host.live_screen.observation = replace(host.live_screen.observation, hand=("8", "7"))
    host.action_feedback = lambda *args, **kwargs: None
    host.frame_id = "dispatch"
    host.live_screen.boxes = [(0, 0, 100, 120), (100, 0, 100, 120)]
    bridge.box.request.state.turns_remaining = 9
    port = NativePort(bridge, "r1", None, None)
    image = object()
    def read(frame, memory):
        action = bridge.legal(bridge.box.request)[0]
        assert action.source_slot == 1
        return Obj(candidates={"play:1": action}), None

    def choose(request, legal):
        bridge.box.pending_action = legal[0]
        return legal[0]

    current = Obj(boxes=host.live_screen.boxes,
                  observation=replace(host.live_screen.observation, hand=("7", "8")))
    host.current_card_target = lambda *_: (current, 0, current.boxes[0])
    port.capture = lambda: image
    port.dialog_top = lambda _: None
    bridge.read = read
    bridge.box.choose = choose

    def execute(fresh, point):
        assert fresh.screen is current and point == (50, 60)
        bridge.tap(*point, phase="card-open")
        return True

    port._execute = execute
    with observe_exam(bridge, "r1", None):
        assert port.dispatch(Obj(screen=host.live_screen, remaining=9), force_skip=False)
        _accept(bridge, ExamResult(1, 7000))
    (row,) = captured[-1].actions
    assert jobs == [(50, 60)] and row["instance_id"] == "copy-B"
    assert (row["source_slot"], row["requested_slot"], row["dispatch_frame_id"]) == (0, 1, "dispatch")
    assert captured[-1].frames[0]["hand_slots"] == [0, 1]
    assert captured[0].frames[0]["hand_slots"] == [1, 0]
    assert captured[-1].request(None, None)["events"][0]["actions"] == [["play", 0]]


@pytest.mark.parametrize("unknown", [None, 0, 1])
def test_unread_bottle_or_unknown_empty_slot_is_not_independent_evidence(captured, unknown):
    from agent.live_decision.idol_road_maa import IdolRoadMaaBattle

    bridge, _ = _bridge()
    host = bridge.host
    rows = [
        dict(state="OCCUPIED", drink_id="14", available=True),
        dict(state="EMPTY"),
        dict(state="EMPTY"),
        dict(state="OCCUPIED", drink_id="14", available=False),
    ]
    if unknown is not None:
        rows[unknown] = {"state": "UNKNOWN"}
    host.drink_reader = Obj(read_slots=lambda img: rows)
    visible = IdolRoadMaaBattle.read_live_drinks(host, None)
    if unknown == 0:
        assert visible[0]["available"] is False
        assert IdolRoadMaaBattle.read_live_drinks(host, None, blocked_slot=0) is None
    assert set(visible) == {0, 3}
    host.live_screen.drinks = visible
    with observe_exam(bridge, "r1", None):
        bridge.legal(bridge.box.request)
    assert ("drinks" in captured[0].frames[0]["observed"]) is (unknown is None)


def test_worker_never_consults_a_loadout_without_evidence_of_order(captured, monkeypatch, tmp_path):
    bridge, _ = _bridge()
    with observe_exam(bridge, "r1", None):
        bridge.legal(bridge.box.request)
    prefix = replace(captured[0], opening=dict(loadout={"seed": "not a loadout"}, order_verified=False))
    monkeypatch.setattr(worker, "_assets", lambda profile: (tmp_path / "absent", None))
    survey = worker.Worker()
    assert survey.evaluate(prefix)["reason"] == "missing_binary"
    sent = []
    asset = tmp_path / "fixed"
    asset.touch()
    monkeypatch.setattr(worker, "_assets", lambda profile: (asset, asset))
    monkeypatch.setattr(worker, "track", lambda _, __, req, **kw: sent.append(req) or dict(status="public"))
    monkeypatch.setattr(worker, "_compare", lambda *_: dict(eligible=False, reason="observation_only"))
    assert survey.evaluate(prefix)["mode"] == "observe"
    assert sent[0]["loadout"] == {} and "pool" not in sent[0]
    assert worker._open(
        replace(prefix, exam=replace(prefix.exam, profile="tower"), opening=dict(document={"opening": {}}, order_verified=False))
    ) == (None, None)


def test_delayed_replay_is_bounded_does_not_block_or_publish_the_candidate(captured, monkeypatch):
    bridge, _ = _bridge()
    with observe_exam(bridge, "r1", None):
        bridge.legal(bridge.box.request)
        _tap(bridge, bridge.legal(bridge.box.request)[0])
        _accept(bridge, ExamResult(1, 15))
    opening, terminal = captured[0], captured[-1]
    window = worker.Worker()
    started, release = Event(), Event()
    output = []

    def evaluate(row):
        if row is opening:
            started.set()
            assert release.wait(10)
        return dict(status="verified", eligible=True)

    monkeypatch.setattr(window, "evaluate", evaluate)
    monkeypatch.setattr(worker, "_write", output.append)
    window.submit(opening)
    assert started.wait(5)
    thread = window.thread
    try:
        for i in range(100):
            window.submit(replace(opening, error=str(i)))
        window.submit(terminal)
        for i in range(100):
            window.submit(replace(opening, exam=replace(opening.exam, attempt=f"other-{i}"), expired=Event()))
        assert window.thread is thread and window.terminal is terminal
    finally:
        release.set()
        thread.join(5)
    assert window.thread is window.pending is window.terminal is None
    assert len(output) == 3 and output[0]["superseded"]
    assert "eligible" not in output[0] and output[0]["eligible_at_capture"]
    assert output[1]["observed_score"] == 15 and output[2]["attempt"] == "other-99"


def test_observed_schedule_mismatch_preserves_result_without_changing_the_schedule(captured, monkeypatch, tmp_path):
    bridge, _ = _bridge()
    with observe_exam(bridge, "r1", None):
        _tap(bridge, bridge.legal(bridge.box.request)[0])
        _accept(bridge, ExamResult(3, 9001))
    prefix = replace(captured[-1], measured=(1, 2, 2, 2, 2, 2, 1, 3, 2))
    asset = tmp_path / "local"
    asset.touch()
    monkeypatch.setattr(worker, "_assets", lambda _: (asset, asset))
    monkeypatch.setattr(worker, "_open", lambda _: (dict(produce_id="produce-008", round="mid1"), dict(counts=[2, 2, 2], order=[2, 3, 1])))

    def only_observe(_, __, request, **kwargs):
        assert request["mode"] == "observe" and "pool" not in request and not request["loadout"]
        assert request["initial"]["exam"]["types"] == list(prefix.measured)
        assert request["events"][-1]["after"] == {"result_score": 9001}
        return dict(status="closed", verified_before_result=False)

    monkeypatch.setattr(worker, "track", only_observe)
    info = worker.Worker().evaluate(prefix)
    assert info["status"] == "closed" and info["verification_issue"] == "schedule_mismatch"
    assert not info["verified_before_result"] and info["candidates"] is None


def test_engine_wire_does_not_leak_local_handles_or_replay_proof(monkeypatch, captured, tmp_path):
    bridge, _ = _bridge()
    with observe_exam(bridge, "r1", None):
        bridge.legal(bridge.box.request)
    task = captured[-1]
    wire = task.request(None, None)
    assert wire["binding"]["handoff"]["frames"][0]["zones"]["hand"] == ["copy-B", "copy-A"]
    external = []

    def run(args, **kwargs):
        external.append(kwargs["input"])
        assert kwargs["env"]["RAYON_NUM_THREADS"] == "2"
        return Obj(stdout=b'{"status":"public"}')

    monkeypatch.setattr("agent.exam_tracker.evidence.subprocess.run", run)
    worker.track(tmp_path / "fake", tmp_path / "db", wire, worker=True)
    assert set(json.loads(external[0])) == {"mode", "loadout", "initial", "events"}
    assert all(key not in external[0] for key in (b"copy-A", b"binding", b"guid", b"seed", b"draw-z"))
