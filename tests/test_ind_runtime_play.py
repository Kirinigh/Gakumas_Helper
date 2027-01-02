"""普通培育执行边界。所有帧、计时和设备回执均为本地模拟。"""

from types import SimpleNamespace as NS
from itertools import count

import numpy as np
import pytest

from agent.production.loop import rescue, advance, pause_flag, date_change, repeat_guard
from agent.production.vision import quick
from agent.production.runtime import play, scenes, live_mode
from agent.production.contracts import Action, Decision, ActionKind, ExecutionResult
from agent.production.vision.ocr import Box, Text
from agent.production.loop.assist import Assist
from agent.production.loop.errors import HandBack, ResumeBlocked, DriveTimeoutError
from agent.production.devices.base import DeviceError
from agent.production.loop.session import Session
from agent.production.runtime.loop import Runtime
from agent.production.loop.landscape import LandscapeGuard
from agent.production.runtime.segments import prior_trace_dirs


def line(text, x=360, y=900):
    return Text(text, Box(x - 20, y - 10, x + 20, y + 10))


def frame(*rows, now=0., width=72, height=128, value=60):
    return NS(img=np.full((height, width, 3), value, np.uint8), t=now, texts=rows)


@pytest.fixture
def rt():
    state = NS(now=0., taps=[], waits=[], notes=[], fresh=frame())
    state.clock = lambda: state.now
    state.device = NS(tap=lambda *point: state.taps.append(point))
    state.screen = NS(shot=lambda: state.fresh)
    state.sleep = state.waits.append
    state.session = NS(recover=lambda *row: state.notes.append(row))
    return state


def session():
    rows = []
    return Session(NS(next_seq=count(1).__next__, write=rows.append, rows=rows), clock=lambda: 0.)


def test_runtime_uses_distinct_handback_classes_and_counts_only_same_kind():
    rt = Runtime(NS(name="mock"), lambda _: None, interrupts=())
    assert issubclass(DriveTimeoutError, ResumeBlocked)
    assert not issubclass(HandBack, ResumeBlocked)
    signal = HandBack("交回", kind="exam_stall", limit=2)
    rt._hand_back(signal)
    rt._hand_back(HandBack("重新观察", kind="dialog", limit=2))
    with pytest.raises(ResumeBlocked, match="第 2 次"):
        rt._hand_back(signal)


def test_guard_state_uses_action_identity_and_does_not_count_detector_jitter():
    guard = repeat_guard.Guard(clock=lambda: 0.)
    make_sig = lambda x, score: repeat_guard.state_sig("HIF_EXAM", {"hand": [{"id": 12, "center": [x, 450]}], "score": score})
    action = Action.use_drink(0)
    key = repeat_guard.action_key(action)
    assert key == repeat_guard.action_key(dict(action.to_dict(), version="ignored"))
    assert key != repeat_guard.action_key(Action.use_drink(1))
    for step in range(1, 5):
        sig = make_sig(step, 1)
        guard.seen("HIF_EXAM", sig)
        assert guard.attempt("HIF_EXAM:drink", sig, key) == step
    assert [event["kind"] for event in guard.events] == ["repeat_no_effect"]
    assert guard.attempt("HIF_EXAM:drink", make_sig(4, 2), key) == 1
    guard.seen("DIALOG", make_sig(4, 2))
    assert guard.streak == 0


def test_session_preserves_third_success_and_records_later_failure_before_stopping():
    s = session()
    action = Action(ActionKind.INTERVAL_END)

    def attempt(ok):
        obs = s.observe(scene="HIF_ROUND_INTERVAL", fields={}, save_frame=False)
        s.record(obs, decision=Decision(action), execution=ExecutionResult(action, ok))

    for ok in (False, False, True):
        attempt(ok)
    assert s.repeat_streak == 3 and not s.recoveries
    with pytest.raises(repeat_guard.RepeatedNoEffect):
        attempt(False)
    assert [step.execution.ok for step in s.trace.rows] == [False, False, True, False]
    assert s.recoveries["tap_no_effect"] == 1


def test_runtime_watch_uses_signed_thumbnail_difference_and_live_limits():
    landscape = LandscapeGuard(active=False)
    runner = Runtime(NS(name="mock"), lambda img: None, landscape=landscape, interrupts=())
    page = NS(name="TRANSITION")
    baseline = frame()
    runner._watch_progress(page, baseline)
    runner._watch_progress(page, frame(now=179., value=53))
    with pytest.raises(ResumeBlocked, match="180s"):
        runner._watch_progress(page, frame(now=180., value=53))
    runner._watch_progress(page, frame(now=181., value=52))
    wide = frame(width=128, height=72, now=382.)
    runner._watch_progress(page, wide)
    assert runner._base is None
    runner._watch_progress(page, frame(width=128, height=72, now=982.))
    with pytest.raises(ResumeBlocked, match="180s"):
        runner._watch_progress(page, frame(width=128, height=72, now=1162.))
    assert not landscape.tick(wide.img) and landscape.in_live(wide.img)
    assert not landscape.in_live(baseline.img) and not landscape.in_live(None)
    baseline.img[16:112, 9:63] = 2
    assert landscape.in_live(baseline.img)
    baseline.img[16:112, 9:63] = 3
    assert not landscape.in_live(baseline.img)


def test_pause_and_manual_hold_overlap_is_counted_once(tmp_path, monkeypatch, rt):
    flag = tmp_path / "pause.flag"
    calls = []
    flow = NS(request_pause=lambda: calls.append("pause"), request_resume=lambda: calls.append("resume"))
    watcher = pause_flag.Watcher(flow, session=NS(note=rt.notes.append), flag=flag)
    monkeypatch.setattr(pause_flag, "time", NS(monotonic=rt.clock, time=rt.clock, strftime=lambda _: "00:00:00"))
    monkeypatch.setattr(pause_flag, "_elapsed", 0.)
    try:
        with pause_flag.hold():
            rt.now = 12.
            flag.write_text("456.7 测试暂停", encoding="utf-8")
            watcher.tick()
            watcher.tick()
            rt.now = 18.
        assert pause_flag.active_clock() == 0 and calls == ["pause"]
        rt.now = 30.
        flag.unlink()
        watcher.tick()
        rt.now = 32.
        assert pause_flag.active_clock() == 2 and calls == ["pause", "resume"]
        assert [item["kind"] for item in watcher.events] == ["rec_pause", "rec_resume"]
        assert "测试暂停" in rt.notes[0]
    finally:
        watcher.stop()


def test_partial_pause_label_keeps_pause_until_watcher_ends(tmp_path):
    flag = tmp_path / "partial.flag"
    flag.write_bytes(b"123 \xe6")
    calls = []
    watcher = pause_flag.Watcher(NS(request_pause=lambda: calls.append("pause"), request_resume=lambda: calls.append("resume")), flag=flag)
    try:
        watcher.tick()
        assert pause_flag.paused() and calls == ["pause"]
    finally:
        watcher.stop()
    assert not pause_flag.paused() and calls == ["pause", "resume"]


def test_advance_interrupted_burst_keeps_click_order_and_cadence(rt):
    frames = iter((1, 2, 3))
    assert advance.burst([], shoot=frames.__next__, click=rt.device.tap, sleep=rt.sleep,
                         header=lambda i: "dialog" if i == 3 else None) == 2
    assert rt.taps == [(12, 12), (12, 12)] and rt.waits == [.4, .4]
    assert advance.burst(["購 入"], shoot=pytest.fail, click=pytest.fail) == 0
    assert advance.burst([], shoot=lambda: 1, click=pytest.fail, in_live=lambda _: True) == 0
    assert advance.burst([], shoot=lambda: 1, click=pytest.fail, quick=lambda _: {}) == 0


def test_unknown_dispatch_propagates_without_fallback_or_extra_sleep(rt):
    def pending(*target):
        rt.taps.append(target)
        raise DeviceError("pending")

    with pytest.raises(DeviceError):
        advance.burst([], shoot=lambda: 123, click=pending, sleep=rt.sleep)
    assistant = Assist("日切换恢复", click=pending, quick=lambda _: {"tap": [20, 30]})
    with pytest.raises(DeviceError):
        date_change._safe_step(assistant, None, [])
    assert rt.taps == [(12, 12), (20, 30)] and not rt.waits


def test_start_performance_only_for_observed_landscape_using_selected_driver(rt):
    with live_mode.bind(driver=live_mode.LiveDriver({}, clock=rt.clock)):
        start = line("TAP TO START", 640, 615)
        assert not scenes.live_start(rt, frame(start))
        assert scenes.live_start(rt, frame(start, width=1280, height=720))
        assert not scenes.live_start(rt, frame(width=1280, height=720))
        assert scenes.live_start(rt, frame(line("作詞"), width=1280, height=720))
    with live_mode.bind(driver=live_mode.LiveDriver({"GKH_PRODUCE_LIVE": "auto"}, clock=rt.clock)):
        assert scenes.live_start(rt, frame(line("SKIP", 1200, 60), width=1280, height=720))
    assert rt.taps == [(640, 615), (640, 612), (1200, 60)]


def test_certificate_and_next_dialogue_prioritize_buttons_and_wait_for_transition(monkeypatch, rt):
    cert = line("TAP で次へ", 357, 1199)
    monkeypatch.setattr(scenes, "screen_texts", lambda _: rt.fresh.texts)
    assert not scenes.tap_next(rt, frame(cert))
    rt.fresh = frame(cert)
    assert not scenes.tap_next(rt, frame(cert, line("ジュエル")))
    assert scenes.tap_next(rt, frame(cert))
    rt.now = 1.4
    assert scenes.tap_next(rt, frame(cert)) and len(rt.taps) == 1
    rt.now = 1.5
    assert scenes.tap_next(rt, frame(cert))
    target = (line("NEXT"), line("ボーカル450以上"))
    assert not scenes.next_goal_talk(rt, frame(*target, line("はい")))
    assert scenes.next_goal_talk(rt, frame(*target, line("……はい。")))
    assert rt.taps == [(357, 1199), (357, 1199), (360, 1030)]


def test_commu_skip_needs_current_bar_and_marks_existing_deck_only_once(rt, monkeypatch):
    rt.session = session()
    rt.session.state.produce = {"deck": [{"card_id": "A"}]}
    monkeypatch.setattr(quick, "commu_bar", lambda img: bool(img[0, 0, 0]))
    hit = {"page": "commu", "tap": (225, 1200)}
    assert play._quick_tap(rt, hit, rt.now)
    rt.now = 1.99
    assert not play._quick_tap(rt, hit, rt.now)
    rt.now = 2.
    rt.fresh.img.fill(0)
    assert not play._quick_tap(rt, hit, rt.now)
    rt.fresh.img.fill(100)
    assert play._quick_tap(rt, hit, rt.now)
    assert rt.taps == [(225, 1200)] * 2
    assert rt.session.state.pending_review == ["produce.deck"]
    assert rt.session.trace.next_seq() == 2


def test_commu_ocr_and_settings_use_screen_not_old_coordinates(rt, monkeypatch):
    old = frame(line("早送り"), line("SKIP", 220, 1201))
    monkeypatch.setattr(scenes, "screen_texts", lambda _: rt.fresh.texts)
    rt.fresh = frame(line("早送り"), line("SKIP", 233, 1100))
    assert not scenes.commu_skip(rt, old)
    rt.fresh = frame(line("早送り"), line("SKIP", 233, 1201))
    assert scenes.commu_skip(rt, old)
    rt.fresh = frame(line("強化済みで獲得する", 312, 714), line("く決定", 539, 1138))
    assert scenes.first_run_settings(rt, frame(line("サポートイベント設定")))
    assert rt.waits == [.5] and rt.notes[0][0] == "dialog"
    assert rt.taps == [(233, 1201), (312, 714), (539, 1138)]


def test_quick_frame_freeze_keeps_copy_and_distinguishes_targets(rt):
    image = frame().img
    intent = {"page": "ACQUIRE", "tap": [120, 750]}
    assert play._quick_tap(rt, intent, 2., image)
    assert not play._quick_tap(rt, intent, 3.99, image)
    assert play._quick_tap(rt, intent, 4., image)
    image[0, 0] = 244
    assert play._quick_tap(rt, intent, 4.01, image)
    assert play._quick_tap(rt, dict(intent, tap=[125, 801]), 4.02, image)
    assert rt.taps == [(120, 750)] * 3 + [(125, 801)]


@pytest.mark.parametrize(("kind", "delay", "xy"), [(None, 15., (12, 12)), ("day_countdown", 4., (40, 380)), ("gift_effect", 1., (12, 12))])
def test_quick_page_kind_specific_fallback(rt, kind, delay, xy):
    hit = NS(name="TRANSITION", fields={"_quick": {"page": "TRANSITION", "fields": {"kind": kind}}})
    assert not play.advance(rt, frame(), hit)
    assert not play.advance(rt, frame(now=delay - .01), hit)
    assert play.advance(rt, frame(now=delay), hit)
    assert rt.taps == [xy]


def test_segment_directory_order_and_same_name_resume(tmp_path):
    names = ["run-r9", "run-r10", "run", "run-r2", "run-r11.bak", "runner", "run-r20"]
    for name in names:
        (tmp_path / name).mkdir()
    current = tmp_path / "run-r20"
    expected = ["run", "run-r2", "run-r9", "run-r10"]
    assert [folder.name for folder in prior_trace_dirs(current)] == expected
    (current / "steps.jsonl").write_text("{}\n", encoding="utf-8")
    assert [folder.name for folder in prior_trace_dirs(current)] == [*expected, current.name]


def test_opening_retries_only_before_start_then_resumes_and_always_flushes(monkeypatch):
    log = []

    def next_step(label):
        log.append(label)
        if len(log) in (1, 4):
            raise date_change.DateChanged()

    monkeypatch.setattr(play, "recover_date_change", lambda *_: log.append("recover"))
    play.segment_with_date_changes(None, NS(flush=lambda: log.append("flush")), new=lambda: next_step("new"),
                                   resume=lambda: next_step("resume"), play_until=lambda: next_step("play"))
    assert log == ["new", "recover", "new", "play", "recover", "resume", "play", "flush"]


def test_resume_respects_recovery_limit_and_preserves_last_observation(monkeypatch):
    s = session()

    def interrupted():
        s.observe(scene="HIF_FINALS_RANKING", fields={"score": 194050}, save_frame=False)
        raise date_change.DateChanged()

    monkeypatch.setattr(play, "recover_date_change", lambda *_: s.recover("date_change", "offline"))
    with pytest.raises(ResumeBlocked, match="超过 2 次"):
        play.segment_with_date_changes(None, s, new=None, resume=interrupted, play_until=pytest.fail)
    assert s.recoveries["date_change"] == 2
    assert len(s.trace.rows) == 1 and s.trace.rows[0].observation.fields["score"] == 194050
    assert s.trace.rows[0].execution is None


def test_quiet_after_countdown_and_blank_burst_on_later_unknown_page(rt):
    play._quick_tap(rt, {"page": "TRANSITION", "fields": {"kind": "day_countdown"}}, 2.)
    hit = NS(name="unknown")
    assert play.advance(rt, frame(now=11.999), hit)
    assert not rt.taps
    assert play.advance(rt, frame(now=12.), hit)
    assert rt.taps == [(12, 12)] * 3 and rt.waits == [.4] * 3
    assert not play.advance(rt, frame(line("次へ"), now=16.), hit)
    assert not play.advance(rt, frame(now=18.), NS(name="HIF_FINALS_RANKING"))
    assert not play.advance(rt, frame(now=19.), NS(name="SELECT_PITEM", fields={"_quick": {"dispatch": "SELECT_PITEM"}}))
    assert len(rt.taps) == 3


def test_result_and_dialog_lookalike_have_distinct_advance_conditions(rt, monkeypatch):
    from agent.production.vision import pages

    result = NS(name="UPGRADE_RESULT")
    lookalike = NS(name="TRANSITION", fields={"kind": "dialog_lookalike"})
    assert play.advance(rt, frame(line("強化しました")), result)
    monkeypatch.setattr(pages, "dialog_header", lambda _: (120, 180))
    assert not play.advance(rt, frame(line("強化しました")), result)
    assert play.advance(rt, frame(line("パラメータボーナス")), lookalike)
    assert not play.advance(rt, frame(line("ＯＫ")), lookalike)
    assert not play.advance(rt, frame(line("リトライ")), lookalike)
    assert rt.taps == [(12, 12)] * 2


def test_confirmed_download_prevents_fallback_without_erasing_loading_time(rt):
    runner = Runtime(NS(name="mock"), lambda _: None, advance=play.advance, interrupts=())
    runner.device.tap = rt.device.tap
    hit = NS(name="LOADING", fields={"_quick": {"page": "LOADING", "tap": None}})
    assert runner._dispatch(None, frame(now=0), hit).kind == "stay"
    download = frame(line("データダウンロード中"), line("27.5%"), now=16)
    assert runner._dispatch(None, download, hit).kind == "stay"
    assert not rt.taps
    assert runner._dispatch(None, frame(line("NOW LOADING"), now=17), hit).kind == "done"
    assert rt.taps == [(12, 12)]


def test_unread_cancel_mirror_requires_unread_dialog_and_right_ok(rt, monkeypatch):
    from agent.production.runtime import unread_story

    monkeypatch.setattr(unread_story, "handle", lambda **opts: opts["cancel"]() or "offline")
    monkeypatch.setattr(scenes, "screen_texts", lambda _: rt.fresh.texts)
    rt.fresh = frame(line("未読のコミュ"), line("スキップ確認"), line("決定", 520, 1160))
    assert scenes.unread_confirm(rt)
    assert rt.taps == [(200, 1160)] and rt.waits == [.5, .8]
    rt.fresh = frame(line("決定", 520, 1160))
    with pytest.raises(RuntimeError, match="キャンセル"):
        scenes.unread_confirm(rt)
    assert len(rt.taps) == 1


def test_banner_requires_bright_face_and_reward_close_respects_occluding_buttons():
    image = np.zeros((1280, 720, 3), np.uint8)
    labels = [("お知らせへ", 1., (290, 1010, 430, 1060))]
    assert date_change.banner_close_button(image, labels) is None
    image[1173:1217, 338:382, 1] = 200
    assert date_change.banner_close_button(image, labels) == (360, 1195)
    assert date_change.banner_close_button(image, labels + [("開始確認", 1., (190, 550, 530, 590))]) is None
    close = {"action": "tap_close"}
    glyph = ("×", 1., (350, 1180, 370, 1200))
    action, why = rescue.check(close, [glyph])
    assert why is None and action == {"action": "tap_close", "xy": (360, 1195)}
    button = ("次へ", 1., (280, 1160, 450, 1220))
    for case in (["購入"], ["残りターン"], ["不合格", "再挑戦"], ["選択してください"]):
        rows = [(word, .95, (20, 80, 140, 100)) for word in case]
        assert rescue.check(close, [glyph, *rows])[0]["action"] == "stop"
    assert rescue.check(close, [button])[0]["action"] == "stop"
    assert rescue.check(close, [glyph, ("本戦へ", 1., (289, 1100, 433, 1120))])[0]["action"] == "stop"


def test_ordinary_photo_evidence_does_not_complete_a_segment_by_itself():
    assert not play._produce_finished(frame(line("次へ"), line("端末保存")))
    assert play._produce_finished(frame(line("アルバム保存"), line("端末保存")))
    assert play._produce_finished(frame(line("メモリーにするフォトを選んでください")))
    assert play._produce_finished(frame(line("選抜試験突破者")))
    assert not play._produce_finished(frame(line("プロデュース完了するまで")))
    assert play._produce_finished(frame(line("完了する")))


def test_unknown_quick_tap_receipt_escapes_guard_and_main_loop_once(rt):
    from agent.production.vision.ocr import bind_ocr

    def send(*target):
        rt.taps.append(target)
        raise DeviceError("Maa input outcome is unknown")

    raw = NS(name="mock", screenshot=lambda: rt.fresh.img, tap=send)
    hit = NS(name="ACQUIRE", source="template", fields={"_quick": {"page": "ACQUIRE", "tap": (28, 39)}})
    runner = Runtime(raw, lambda img: hit, interrupts=(), advance=play.advance, clock=rt.clock, sleep=rt.sleep)
    with bind_ocr(lambda _: [], read_line=lambda *_: []), pytest.raises(DeviceError, match="outcome is unknown"):
        runner.run(lambda: False, max_steps=3)
    assert rt.taps == [(28, 39)] and not rt.waits


def test_title_recovery_uses_current_task_and_does_not_mask_account_or_device_errors(rt, monkeypatch):
    from agent.production.vision import classify
    from agent.production.runtime import nav

    seen = []
    monkeypatch.setattr(nav, "home_button", lambda f: NS(center=(43., 1190.)))
    monkeypatch.setattr(classify, "classify", lambda image: NS(name="home" if image is rt.fresh.img else "unknown"))

    def recover(shoot, tap, ocr, home, *, home_button):
        image = shoot()
        assert home(image) and not home(None)
        seen.append(image)
        tap(*home_button(image))
        return False

    monkeypatch.setattr(date_change, "recover_to_home", recover)
    with pytest.raises(ResumeBlocked, match="没回到首页"):
        play.recover_date_change(rt, rt.session)
    assert rt.taps == [(43, 1190)] and seen == [rt.fresh.img]
    assert rt.notes[0][0] == "date_change"

    for exception in (date_change.DataLinkBlocked, DeviceError):
        def fail(*args, **kwargs):
            raise exception("未恢复")

        monkeypatch.setattr(date_change, "recover_to_home", fail)
        with pytest.raises(exception, match="未恢复"):
            play.recover_date_change(rt, rt.session)
    assert len(rt.taps) == 1


def test_quick_classification_does_not_convert_a_stop_to_a_blank_tap(rt):
    def stop(_):
        raise ResumeBlocked("任务已停止")

    with pytest.raises(ResumeBlocked, match="任务已停止"):
        Assist("日切换恢复", click=rt.device.tap, quick=stop).step(None, [])
    assert not rt.taps


def test_failure_reading_skip_bar_never_replays_old_target(rt):
    def unavailable():
        raise OSError("无可用画面")

    rt.screen.shot = unavailable
    assert not play._quick_tap(rt, {"page": "commu", "tap": (225, 1200)}, 1.)
    assert not rt.taps


def test_shared_advance_keeps_positive_scenes_countdown_and_blocked_words(rt):
    hit = NS(name="unknown")
    assert not play.advance(rt, frame(line("購入")), hit)
    rt._countdown_at = 1.
    assert play.advance(rt, frame(now=2.), hit)
    assert not play.advance(rt, frame(line("破棄"), now=11.), hit)
    assert not rt.taps
    assert play.advance(rt, frame(line("NEXT"), line("Vi 580以上"), now=12.), hit)
    assert rt.taps == [(360, 1030)]
    assert play.advance(rt, frame(now=15.), hit)
    assert rt.taps[1:] == [(12, 12)] * 3
