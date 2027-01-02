"""培育交回。使用 GKH 原运行循环和输入回执，画面、读字及 Maa 作业均为本地模拟。"""

from types import SimpleNamespace as Obj

import cv2
import numpy as np
import pytest

from agent.production.loop import pause_flag, date_change
from agent.production.vision import quick, classify, card_move, ui_templates
from agent.production.devices import base
from agent.production.runtime import nav, loop, guard, finish, scenes, opening, live_mode, photo_pick, retry_handoff
from agent.production.vision.ocr import Box, Text
from agent.production.runtime.frame import Frame
from agent.live_decision.live_core.device import MaaDevice


def row(label, x=360, y=1100):
    return Text(label, Box(x - 16, y - 10, x + 16, y + 10))


def page(*words, buttons=None):
    return Obj(texts=[row(word) if isinstance(word, str) else word for word in words], buttons=buttons or {})


HOME = page(buttons={'Daily.ButtonHomeCurrent': (85, 1185)})
RESUME = page('プロデュース再開', row('く再開する', 504, 1160))
CONFIRM = page('2.開始確認', row('H.I.F 本戦へ', 360, 1078))
PHOTO = 'メモリーにするフォト'
SAVE = '選択したフォトをメモリーとして保存しますか?'
TABS = ('基本情報', '編成', 'アビリティイベント', '履歴', '次へ')


class Clock:
    t = 0.

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


@pytest.fixture(autouse=True)
def preferences(monkeypatch):
    for key in ('GKH_PRODUCE_LIVE', 'GKH_PHOTO_PICK', 'GKH_UNREAD_STORY'):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(pause_flag, 'ENABLED', False)


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setattr(quick, 'commu_bar', lambda _: False)
    monkeypatch.setattr(quick, 'quick_page', lambda _: None)
    monkeypatch.setattr(card_move, 'is_card_move', lambda _: False)
    monkeypatch.setattr(classify, 'classify_scene', lambda _: classify.UNKNOWN)
    monkeypatch.setattr(guard, 'screen_texts', lambda *_: ())
    monkeypatch.setattr(ui_templates, 'box', lambda key: {'Produce.BoxProduceOngoing': Box(179, 937, 551, 1091)}[key])

    def find(frame, key, **kwargs):
        if key in frame.buttons:
            return row('', *frame.buttons[key])

    monkeypatch.setattr(nav, 'find', find)

    def run(*pages, failure=None, landscape=False):
        result = Obj(taps=[], receipts=[], observed=[], owned=True)
        clock = Clock()
        raw = np.full((720, 1280, 3) if landscape else (1280, 720, 3), 73, np.uint8)

        def dispatch(*point):
            result.taps.append(point)
            n = len(result.taps)
            job = Obj(job_id=100 + n, succeeded=True, failed=False)
            job.wait = lambda: None if failure == n else job
            return job

        def capture():
            return Obj(wait=lambda: Obj(succeeded=True, get=lambda: raw))

        controller = Obj(post_click=dispatch, post_screencap=capture)
        owner = Obj(tasker=Obj(stopping=False, controller=controller))
        device = MaaDevice(owner, lambda: result.owned, log=result.receipts.append, geometry=base)
        result.rt = rt = loop.Runtime(device, lambda _: classify.UNKNOWN, interrupts=(), clock=clock, sleep=clock.sleep)
        sequence = iter(pages)

        def shot():
            data = next(sequence, pages[-1])
            result.observed.append(data)
            frame = Frame(device.screenshot(), clock())
            frame.texts, frame.buttons, frame.has_dialog = data.texts, data.buttons, False
            rt.screen.frame = frame
            return frame

        rt.screen.shot = shot
        return result

    return run


def test_live_settings_restore_on_error_and_retry_cannot_be_delegated(monkeypatch):
    monkeypatch.setenv('GKH_PHOTO_PICK', 'stop')
    monkeypatch.setenv('GKH_RETRY_HANDOFF', '1')
    before, active = live_mode.driver(), live_mode.LiveDriver({'GKH_PRODUCE_LIVE': 'auto'})
    assert live_mode.mode() == 'play' and photo_pick.mode() == 'stop'
    assert not retry_handoff.enabled() and not retry_handoff.enabled({'GKH_RETRY_HANDOFF': '1'})
    with live_mode.bind(driver=active, photo_override='auto'):
        assert live_mode.driver() is active
        assert photo_pick.mode({'GKH_PHOTO_PICK': 'stop'}) == 'auto'
        with pytest.raises(RuntimeError), live_mode.bind(driver=live_mode.LiveDriver({'GKH_PRODUCE_LIVE': 'pick'})):
            assert photo_pick.mode() == 'stop'
            raise RuntimeError
        assert live_mode.driver() is active and photo_pick.mode() == 'auto'
    assert live_mode.driver() is before and photo_pick.mode() == 'stop'


def test_song_page_skip_confirmation_and_next_performance():
    clock, sent = Clock(), []
    driver = live_mode.LiveDriver({'GKH_PRODUCE_LIVE': 'auto'}, clock)

    def step(*items):
        return driver.step(1280, 720, items, lambda *p: sent.append(p), pytest.fail)

    assert step(('TAP TO　START', (640, 650))) == 'start'
    assert step(('SKIP', (1220, 40))) == 'skip'
    clock.sleep(.4)
    assert step(('SKIP', (1220, 40))) is None
    assert step(('終了する', (800, 600))) is None
    assert step(('ライブ終了確認', (490, 280)), ('終了しますか?', (480, 450)),
                ('キャンセル', (520, 600)), ('終了する', (800, 600))) == 'confirm'
    clock.sleep(31.)
    assert step(('作曲', (160, 430))) == 'start'
    assert sent == [(640, 650), (1220, 40), (800, 600), (640, 612)]


@pytest.mark.parametrize('w,h', [(1280, 720), (1920, 1080)])
def test_skip_without_text_uses_the_top_right_icon(w, h):
    image = np.full((720, 1280, 3), 70, np.uint8)
    assert live_mode.find_skip_icon(image) is None
    points = np.array([[1184, 63], [1184, 94], [1201, 79]], np.int32)
    cv2.polylines(image, [points], True, (245, 245, 245), 3)
    cv2.rectangle(image, (1202, 62), (1204, 95), (245, 245, 245), -1)
    x, y = live_mode.find_skip_icon(cv2.resize(image, (w, h)))
    assert (x, y) == pytest.approx((1194 * w / 1280, 79 * h / 720), abs=6)


def test_live_only_runs_in_landscape_and_preserves_play():
    taps = []
    rt = Obj(device=Obj(tap=lambda *p: taps.append(p)))
    frame = page(row('TAP TO START', 380, 555))
    frame.img = np.zeros((1280, 720, 3), np.uint8)
    assert not scenes.live_start(rt, frame)
    frame.img = frame.img.transpose(1, 0, 2)
    assert scenes.live_start(rt, frame)
    frame.texts = [row('SKIP', 1175, 75)]
    assert not scenes.live_start(rt, frame)
    assert taps == [(380, 555)]


def test_manual_watch_observes_the_user_without_ever_dispatching():
    clock = Clock()
    driver = live_mode.LiveDriver({'GKH_PRODUCE_LIVE': 'watch'}, clock, sleep=clock.sleep)
    song = [('TAP TO START', (640, 650))]
    frames = iter([[], song, [], []])
    assert driver.step(1280, 720, song, pytest.fail, lambda: (1280, 720, next(frames))) == 'watched'
    assert clock() == 12.
    clock.sleep(31.)
    with pytest.raises(live_mode.LiveWatchTimeout):
        driver.step(1280, 720, song, pytest.fail, lambda: (1280, 720, song))


def test_reveal_quota_and_skip_cooldown_reset_for_a_new_performance():
    clock, sent = Clock(), []
    driver = live_mode.LiveDriver({'GKH_PRODUCE_LIVE': 'auto'}, clock)
    for _ in range(10):
        driver.step(1280, 720, (), lambda *p: sent.append(p), pytest.fail)
        clock.sleep(8.)
    assert sent == [(640, 360)] * 6
    clock.sleep(31.)
    assert driver.step(1280, 720, (), pytest.fail, pytest.fail) is None


@pytest.mark.parametrize('words,result', [
    (('MEMORY', '生成'), True), (('MEMORY', 'このメモリーを生成'), False),
    (TABS, True), (('編成', '履歴', '次へ'), False), ((*TABS, 'キヤンセル'), False),
    (('メモリー変換', 'メモリーー覧', '次へ'), True),
    (('メモリー変換', 'メモリー再生成', '次へ'), False),
])
def test_memory_result_is_distinct_from_regen_and_partial_detail(words, result):
    assert photo_pick.is_memory_result(words) is result


def test_manual_selection_requires_evidence_after_an_enlarged_photo_or_save():
    assert photo_pick.on_photo_page(['メモリーにするフオト'], least=2)
    assert not photo_pick.on_photo_page(['端末保存', '端末保存'], least=2)
    assert photo_pick.on_photo_page(['アルバム保存', '端末保存'], least=2)
    assert not photo_pick.is_saving(['このフォトをアルバムに保存'])
    clock = Clock()
    sequence = iter([[PHOTO], *[['×']] * 12, [PHOTO], [SAVE], ['保存中'], [], [], []])
    assert photo_pick.wait(texts=lambda: next(sequence), sleep=clock.sleep, clock=clock) == 'user'
    assert clock() == 19 * 1.5
    clock = Clock()
    assert photo_pick.wait(texts=lambda: ['×'], sleep=clock.sleep, clock=clock) == 'unknown'
    assert clock() >= 60.


def test_saved_game_home_slide_in_and_resume_are_distinct_steps(rig):
    run = rig(HOME, HOME, HOME, page('プロデュース再開'), RESUME, page('残りターン'))
    calls = []

    def resume_scope(step, timeout, label):
        calls.append((timeout, label))
        return run.rt.drive(step, timeout, label)

    assert finish.resume_produce(run.rt, drive=resume_scope) == 'resumed'
    assert calls == [(40., '续跑进培育')]
    assert run.taps == [(365, 1014), (504, 1160)]
    assert [item['job_id'] for item in run.receipts] == [101, 102]


@pytest.mark.parametrize('label', ['NIA_SALES_EVENT', 'HIF_EXAM_BRIEFING', 'move', 'briefing'])
def test_reentry_at_existing_scene_has_no_start_or_tap(label, rig, monkeypatch):
    run = rig(page('審査 基準', '合格 条件') if label == 'briefing' else page())
    monkeypatch.setattr(card_move, 'is_card_move', lambda _: label == 'move')
    run.rt.classify = lambda _: Obj(name=label)
    assert finish.resume_produce(run.rt) == 'already'
    assert run.taps == [] and not run.receipts


def test_partial_briefing_and_communication_title_do_not_resume_or_click_close(rig):
    run = rig(page('審査基準', 'X タイトルへ', buttons={'Common.ButtonIconClose': (212, 1160)}))
    with pytest.raises(loop.DriveTimeoutError):
        finish.resume_produce(run.rt, timeout=9.)
    assert not run.taps


def test_title_recovery_is_separate_and_never_forces_an_opening(rig, monkeypatch):
    run = rig(page('プロデューサーID', 'メニュー'))
    monkeypatch.setattr(date_change, 'recover_to_home', lambda *a: False)
    with pytest.raises(loop.ResumeBlocked, match='标题页'):
        finish.resume_produce(run.rt)
    assert not run.taps


def test_qualifier_photo_result_and_reward_return_without_starting_finals(rig):
    run = rig(page(PHOTO, row('次へ', 342, 1158)), page(PHOTO, '保存中', '次へ'),
              page(PHOTO, SAVE, row('決定', 513, 1164), '次へ'), page('MEMORY', '生成', buttons={
                  'InProduce.End.ButtonGenerate': (360, 1093)}),
              page(*TABS, buttons={'Produce.SaveMemoPic.ButtonConfirm': (513, 1164)}),
              page('獲得アイテム', 'メモリー再生成チケット', 'OK'), page('→完了する'), CONFIRM)
    assert finish.finish_produce_end(run.rt) is True
    assert run.taps == [(342, 1158), (513, 1164), (360, 1093), (360, 1100), (360, 1100), (360, 1100)]
    assert [item['job_id'] for item in run.receipts] == list(range(101, 107))
    assert not getattr(run.rt, 'finished', False)  # 仅调用路线能核销考试与回执。


@pytest.mark.parametrize('boundary', [CONFIRM, page(buttons={opening.FINALS_START_BUTTON: (360, 1078), 'Common.ButtonNext': (360, 1078)})])
def test_start_boundary_never_submits_a_paid_job(rig, boundary):
    waiting = rig(boundary)
    assert finish.on_produce_end(waiting.rt, boundary, None) is finish.END
    assert not waiting.taps
    returning = rig(boundary, page('ホーム移動確認', row('OK', 521, 1138)), HOME)
    assert finish.finish_produce_end(returning.rt, go_home=True) is True
    assert returning.taps == [(85, 1185), (521, 1138)]


@pytest.mark.parametrize('payment', ['ジュエルを消費します', 'チケットを1枚使用します', 'メモリー再生成'])
def test_regen_cancels_only_when_cancel_is_visible(rig, payment):
    run = rig(page(payment, row('決定', 520, 1165)))
    no_cancel = run.rt.screen.shot()
    state = {'waited': 60.}
    assert finish._regen_dialog(run.rt, no_cancel, finish._texts(no_cancel), state)
    assert not run.taps
    no_cancel.texts.append(row('キャンセル', 217, 1165))
    for _ in range(2):
        assert finish._regen_dialog(run.rt, no_cancel, finish._texts(no_cancel), state)
    assert run.taps == [(217, 1165)]


def test_context_only_confirmation_after_memory_does_not_spend(rig):
    result = page(*TABS)
    run = rig(result, page('決定', buttons={'Produce.SaveMemoPic.ButtonConfirm': (518, 1139)}), HOME)
    assert finish.finish_produce_end(run.rt)
    assert run.taps == [(360, 1100)]


def test_story_text_cannot_terminate_settlement_or_repeat_skip(rig, monkeypatch):
    story = page('本戦へ行こう', 'ログ', '早送り', row('SKIP', 233, 1197))
    run = rig(story, story, story, CONFIRM)
    monkeypatch.setattr(scenes, 'screen_texts', lambda _: story.texts)
    assert finish.finish_produce_end(run.rt)
    assert run.taps == [(233, 1197)]


@pytest.mark.parametrize('failure', [None, 1, 2])
def test_allowance_lock_and_blank_keep_separate_receipts(rig, failure):
    run = rig(page(buttons={'InProduce.LootboxSliverLock': (355, 719)}), failure=failure)
    current = run.rt.screen.shot()
    if failure:
        with pytest.raises(base.DeviceError, match='outcome is unknown'):
            finish.on_allowance(run.rt, current, None)
        assert run.rt.raw_device.last_dispatch.status == 'unknown'
    else:
        assert finish.on_allowance(run.rt, current, None) is loop.DONE
    assert run.taps == [(355, 719), (12, 12)][:failure]
    assert len(run.receipts) == (failure or 2)


def test_ownership_revoked_before_allowance_dispatch(rig):
    run = rig(page())
    current = run.rt.screen.shot()
    run.owned = False
    with pytest.raises(base.DeviceUnavailable, match='ownership'):
        finish.on_allowance(run.rt, current, None)
    assert run.taps == []


@pytest.mark.parametrize('failure', [None, 1])
def test_only_opening_charges_the_handed_back_finals_button(rig, failure):
    from copy import deepcopy

    from agent.route.cultivation_opening import CultivationOpening

    # 选拔结束时仅剩按钮模板与报价，开始确认文字未读出。
    boundary = page('80→60', buttons={opening.FINALS_START_BUTTON: (360, 1078)})
    saved = []
    run = rig(*([boundary] * 5), page(), failure=failure)
    run.rt.classify = lambda _: classify.PageHit('ACTION_SELECT')
    entry = CultivationOpening(costs={'main': 20}, persist=lambda starts: saved.append(deepcopy(starts)), refill=None)
    assert finish.finish_produce_end(run.rt) and opening.on_start_confirm(run.rt.screen.frame)
    assert not entry.starts and not run.taps
    if failure:
        with pytest.raises(base.DeviceError, match='outcome is unknown'):
            entry.enter(run.rt, 'main', skin='i_card-skin-hski-3-018')
    else:
        entry.enter(run.rt, 'main', skin='i_card-skin-hski-3-018')
    assert run.taps == [(360, 1078)]
    assert saved[0] == {'main': dict(quoted_ap=dict(before=80, after=60, cost=20), sdk_success=None, job_id=None)}
    if failure:
        assert len(saved) == 1 and entry.starts == saved[0]
    else:
        assert len(saved) == 2 and saved[-1]['main']['sdk_success'] is True
        assert saved[-1]['main']['job_id'] == run.rt.raw_device.last_dispatch.receipt_id == 101


def test_hif_recovery_respects_a_pending_download_before_resuming(rig):
    from agent.route.hif_campaign import _resume_entry
    from agent.route.cultivation_run import _resume_hif_save

    download = page('データダウンロード中', '5.01%')
    run = rig(download, download, RESUME, RESUME, page())
    assert _resume_entry(finish, RESUME, classify.UNKNOWN, (800, 640, 1030)) is finish.resume_produce
    assert _resume_hif_save(run.rt) == 'resumed'
    assert run.taps == [(504, 1160)]
    assert run.rt._download_pct == 5.01


def test_qualifier_evaluation_returns_to_the_existing_produce_loop_after_live(rig, monkeypatch):
    from agent.route.cultivation_run import _resume_hif_save

    run = rig(page('選抜試験評価', '16492', 'TAPで次へ'))
    seen = {'quick_tap_de_next'}
    monkeypatch.setattr(quick, '_white_hit', lambda _, key: key in seen)
    run.rt.classify = lambda _: classify.PageHit('TRANSITION', 'quick', fields={'kind': 'tap_hint'})
    assert not finish._in_session(run.rt, run.rt.screen.shot(), ['TAPで次へ'])
    seen.add('quick_select_eval_title')
    assert _resume_hif_save(run.rt) == 'already'
    assert not run.taps


def test_auto_performance_from_the_product_logs_only_successful_taps(rig):
    from agent.route.campaign_entry import presentation_mode

    events = []
    run = rig(page(), failure=2, landscape=True)
    run.rt.screen.shot()
    with presentation_mode('auto', log=events.append):
        assert photo_pick.mode() == 'auto'
        step = live_mode.driver().step
        assert step(1280, 720, [('TAP TO START', (640, 650))], run.rt.device.tap, pytest.fail) == 'start'
        with pytest.raises(base.DeviceError, match='outcome is unknown'):
            step(1280, 720, [('SKIP', (1190, 67))], run.rt.device.tap, pytest.fail)
    assert events == [dict(event='hiro_live_performance_action', action='start')]
    assert live_mode.mode() == 'play'


@pytest.mark.parametrize('pending', ['exam', 'receipt', 'exchange', None])
def test_only_unresolved_exam_input_can_hold_an_observed_settlement(rig, tmp_path, pending):
    from agent.route.cultivation_dispatch import RouteReceipts, finish_segment

    run = rig(page('→完了する'), CONFIRM)
    records, cleared = [], []
    trace = Obj(open_exam='qualify-2' if pending == 'exam' else None, native_position=tmp_path / 'exam.json',
                log=records.append, mode='qualify', seq=9)
    if pending == 'receipt':
        trace.native_position.write_text('{"pending":{"job_id":89}}', encoding='utf-8')
    notes = []
    state = Obj(pending_review=[], field_status={}, produce={'deck': [], 'produce_point': 80})
    run.rt.session = Obj(trace=trace, state=state, note=notes.append)
    report = {}
    if pending == 'exchange':
        report['route_pending'] = dict(page='CONSULT', segment=trace.mode, job_id=21, item=dict(index=3, card_id='A'))
    run.rt.raw_device.route_receipts = RouteReceipts(run.rt.raw_device, report, lambda: cleared.append(True))
    if pending in ('exam', 'receipt'):
        with pytest.raises(loop.ResumeBlocked):
            finish_segment(run.rt)
        assert not (records or cleared or run.taps or run.observed or getattr(run.rt, 'finished', False))
    else:
        assert finish_segment(run.rt) is True
        assert run.rt.finished and not report and run.taps == [(360, 1100)]
        assert cleared == ([True] if pending == 'exchange' else [])
        assert state.produce == {'deck': [], 'produce_point': 80}
        assert state.pending_review == (['produce.deck'] if pending == 'exchange' else [])
        if pending == 'exchange':
            assert len(notes) == 1 and '21' in notes[0]
        assert records == [dict(event='cultivation_segment_returned', segment='qualify', sequence=9)]


def test_stop_photo_setting_only_observes_until_result_is_visible(monkeypatch, rig):
    monkeypatch.setenv('GKH_PHOTO_PICK', 'stop')
    run = rig(page(PHOTO), page('×'), page(PHOTO, SAVE, '決定'), page('保存中'),
              page(*TABS), page(*TABS), page(*TABS), CONFIRM)
    assert finish.finish_produce_end(run.rt)
    assert run.taps == [(360, 1100)]  # 唯一动作是回忆详情的下一步。
    assert run.receipts[0]['frame'] == 7
