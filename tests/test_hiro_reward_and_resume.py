"""Replay title, reward and exchange handlers with the local Maa runtime."""

from types import SimpleNamespace

import numpy as np
import pytest

from agent.production import contracts
from agent.production.loop import assist, rescue
from agent.production.loop import date_change as date
from agent.production.vision import ocr
from agent.production.vision import deck as vision
from agent.production.produce import card_ops
from agent.production.produce import drink_swap as swap
from agent.production.runtime import nav, loop, finish
from agent.production.runtime import interrupts as comm
from agent.production.runtime import nia_sample as nia
from agent.production.produce.hif import HifCore
from agent.route.hiro_cultivation import _hiro_card_changes


def test_hif_overflow_scrolls_past_two_long_rewards_before_replacing_first_owned_drink():
    from agent.route.hiro_cultivation import _hiro_reward_drink_button

    old_resolve = swap.resolve_overflow
    now, actions = [0.], []
    view = dict(offset=0, held=True, received=False, done=False)

    def shot():
        image = np.full((1280, 720, 3), 248, np.uint8)
        if not view['done']:
            for y, on in ((481, view['received']), (733, False), (1069, view['held'])):
                y -= view['offset']
                image[y-13:min(1066, y+14), 616:643] = (0, 120, 255) if on else (200, 200, 200)
        return image

    def rows(_):
        if view['done']:
            return []
        y = 905 - view['offset']
        return [('手持ちのドリンク', 1., (60, y-15, 310, y+15)), ('残す', 1., (330, 1140, 390, 1170))]

    def swipe(x, y, xx, yy):
        actions.append(('scroll', y - yy))
        view['offset'] += y - yy

    def click(_, y):
        actions.append(('click', y))
        if y + view['offset'] == 1069:
            view['held'] = False
        elif y == 481 and not view['held']:
            view['received'] = True
        elif y == 1155 and view['received']:
            view['done'] = True

    with _hiro_reward_drink_button():
        result = swap.resolve_overflow([0], receive_indexes=[0], held=[dict(center=(100, 1006))],
            incoming=dict(center=(100, 732)), shoot=shot, swipe=swipe, click=click, ocr=rows, calib=False,
            clock=lambda: now[0], sleep=lambda t: now.__setitem__(0, now[0] + t))
    assert result.ok and view['done'] and swap.resolve_overflow is old_resolve
    assert actions == [('scroll', 250), ('click', 819), ('scroll', -250), ('click', 481), ('click', 1155)]


def test_hiro_title_loading_suppresses_only_blind_taps_and_keeps_real_buttons(monkeypatch):
    from agent.route.hiro_cultivation import _hiro_title_loading

    original = date._safe_step
    monkeypatch.setattr(nia, '_connecting', lambda img: img == 'template')
    monkeypatch.setattr(date, '_event_login_bonus', lambda _: False)
    monkeypatch.setattr(assist, '_default_quick', lambda _: None)
    monkeypatch.setattr(rescue, 'LLM_UNKNOWN', False)
    frames = iter(('loading', 'connecting', 'template', 'other', 'button', 'home'))
    footer = (592, 1206, 664, 1221)
    rows = {'loading': [('LOADING', .99, footer)], 'connecting': [('CONNECTING', .95, footer)],
            'template': [], 'other': [('LOADING', .9, (9, 10, 89, 30))],
            'button': [('LOADING', .99, footer), ('TAP TO START', .99, (300, 960, 440, 990))]}
    taps = []
    with _hiro_title_loading(date, nia):
        assert date.recover_to_home(lambda: next(frames), lambda *p: taps.append(p), rows.get,
                                    lambda img: img == 'home', sleep=lambda _: None)
    assert date._safe_step is original
    assert taps == [date.BLANK_TAP, (370, 975)]


@pytest.mark.parametrize('path', ['resume', 'advance'])
def test_pending_title_after_retry_uses_hiro_recovery_without_advancing(monkeypatch, path):
    from agent.route.hiro_cultivation import _resume_hiro_hif, _advance_cultivation

    monkeypatch.setattr(nav, 'find', lambda *_: None)
    calls = []
    frame = SimpleNamespace(boxes=[], dialog={}, texts=[])
    rt = SimpleNamespace(drive=lambda step: step(frame))
    monkeypatch.setattr(finish, 'resume_produce', lambda runtime, *, drive: drive(lambda _: calls.append('resume')))

    def run(page):
        if path == 'resume':
            return _resume_hiro_hif(rt)
        return _advance_cultivation(lambda *_: calls.append('advance'), rt, frame, SimpleNamespace(name=page))

    footer = ('LOADING', .99, (587, 1203, 664, 1221))
    version = ('Ver 321', .70, (36, 41, 135, 71))
    frame.boxes = [footer, ('プロデューサーID:タップで表示', .99, (31, 63, 313, 96)),
                   ('データ連携', .96, (41, 105, 156, 147))]
    with pytest.raises(date.DateChanged):
        run('unknown')
    frame.boxes = [footer]
    assert not run('unknown')
    frame.boxes = [version, ('ゲームデータのダウンロードを行います', .99, (62, 953, 494, 977)),
                   ('決定', .99, (489, 1140, 556, 1177))]
    with pytest.raises(date.DateChanged):
        run('DIALOG')
    assert not calls
    frame.boxes.pop(0)  # An in-cultivation download is not a title return.
    run('DIALOG')
    assert calls == [path]


def test_resume_download_waits_for_the_save_instead_of_entering_the_comic(monkeypatch):
    from agent.route.hiro_cultivation import _resume_hiro_hif

    monkeypatch.setattr(nav, 'find', lambda *_: None)
    comic = SimpleNamespace(t=0., texts=[SimpleNamespace(text=t) for t in ('データダウンロード中', '5.06%')])
    saved = SimpleNamespace(texts=[SimpleNamespace(text='プロデュース再開')])
    frames = iter((comic, saved))
    seen = []

    def wait(pred, timeout):
        assert timeout == date.MAX_RECOVER_S
        assert not pred(comic)
        assert rt._comm_retry == (0, 0, 3)
        comic.t += loop.LOADING_DL_RECHECK_S
        comic.texts[-1].text = '5.73%'
        assert not pred(comic)
        assert rt._comm_retry is None
        return pred(saved), saved

    def resume(runtime, *, drive):
        assert runtime is rt and runtime.drive is original
        return drive(lambda frame: seen.append(frame) or ('resumed' if frame is saved else 'already'))

    monkeypatch.setattr(finish, 'resume_produce', resume)
    rt = loop.Runtime(SimpleNamespace(name='offline'), lambda _: None)
    rt.drive, rt.wait_until = lambda step: step(next(frames)), wait
    original = rt.drive
    rt._comm_retry = (0, 0, 3)
    assert _resume_hiro_hif(rt) == 'resumed'
    assert seen == [saved]


def test_title_download_keeps_hiro_retry_count_until_progress():
    from agent.route.hiro_cultivation import _hiro_title_loading

    rt = loop.Runtime(SimpleNamespace(name='offline'), lambda _: None)
    rt._comm_retry = (0, 0, 6)
    retry = rt._comm_retry
    readings = iter(((0, '15.11%'), (1, '16.20%'), (30, '15.11%'), (65, '10%'), (90, '27.06%')))
    counts = []

    def shot():
        counts.append(rt._comm_retry)
        reading = next(readings, None)
        if not reading:
            return None
        t, percent = reading
        texts = [SimpleNamespace(text=word) for word in ('データダウンロード中', percent)]
        rt.screen.frame = SimpleNamespace(t=t, img=object(), texts=texts)
        return rt.screen.frame.img

    def ocr(_):
        return [(row.text, .99, (45, 1203, 382, 1225)) for row in rt.screen.frame.texts]

    with _hiro_title_loading(date, nia, rt):
        assert date.recover_to_home(shot, lambda *_: pytest.fail('download tap'), ocr,
                                    lambda img: img is None, sleep=lambda _: None)
    assert counts == [retry] * 5 + [None]
    assert rt._download_pct == 27.06


def test_pending_title_rechecks_communication_with_the_same_runtime(monkeypatch):
    from agent.route.hiro_cultivation import _hiro_title_loading

    messages = [('通信エラー', .99, (66, 900, 256, 930)),
                ('通信環境の良い場所でリトライしてください', .98, (57, 1052, 540, 1080)),
                ('タイトルヘ', .99, (163, 1140, 313, 1176)), ('リトライ', .99, (466, 1140, 578, 1176))]
    first = SimpleNamespace(has_dialog=True, boxes=messages, dialog={'kind': 'comm_error'})
    other = SimpleNamespace(has_dialog=False, boxes=[])
    taps = []
    rt = SimpleNamespace(screen=SimpleNamespace(frame=first, shot=lambda: other), device=SimpleNamespace(
        tap=lambda *p: taps.append(p)), sleep=lambda _: None)
    monkeypatch.setattr(date, '_safe_step', lambda *_: pytest.fail('blank fallback'))
    monkeypatch.setattr(date, '_event_login_bonus', lambda _: False)
    original = date.recover_to_home

    def recover(frame):
        rt.screen.frame = frame
        frames = iter((frame, None))
        return date.recover_to_home(lambda: next(frames), rt.device.tap, lambda f: f.boxes,
                                    lambda img: img is None, sleep=rt.sleep, home_button=lambda _: (131, 1160))

    with _hiro_title_loading(date, nia, rt):
        assert recover(first)
        assert taps == []
        rt.screen.shot = lambda: first
        assert recover(first)
        assert taps == [(522, 1158)]
        assert rt._comm_retry[-1] == 1 <= comm.COMM_RETRY_MAX
        assert recover(other)
        assert taps == [(522, 1158), (131, 1160)]
    assert date.recover_to_home is original


def test_hiro_change_recovers_letter_hidden_by_effect_icons():
    row = [(144, 947), (283, 947), (422, 947), (560, 946)]
    noise = [(92, 934), (107, 934)]
    original = vision._change1_row
    with _hiro_card_changes():
        assert vision._change1_row(noise + row) == row
        assert vision._change1_row(row) == row
        assert vision._change1_row(row[1:]) == row[1:]
    assert vision._change1_row is original


@pytest.mark.parametrize('xs', [(213, 352, 491), (144, 283, 421, 560)])
def test_hiro_change_uses_observed_card_row_including_event_column(xs):
    core, cards = HifCore, card_ops
    previous = core._stage1_x, cards._stage1_mark
    fields = dict(candidates=[dict(index=k, center=(x + 9, 898)) for k, x in enumerate(xs)])
    host = SimpleNamespace(s=SimpleNamespace(state=SimpleNamespace(page_fields=fields)))
    marks = [SimpleNamespace(rect=SimpleNamespace(x1=x, y1=946)) for x in xs]
    # The fourth candidate's art also matched a letter, 56 pixels above the row.
    extra = SimpleNamespace(rect=SimpleNamespace(x1=582, y1=890))
    with _hiro_card_changes():
        for k, target in enumerate(marks):
            center = core._stage1_x(host, k)
            assert center == xs[k] + 9
            assert cards._stage1_mark([extra, *reversed(marks)], k, center) is target
            assert cards._stage1_mark([extra, *(m for m in marks if m is not target)], k, center) is None
        fields['candidates'] = []
        assert core._stage1_x(host, 0) is None
        assert cards._stage1_mark(marks, 0) is previous[1](marks, 0)
    assert previous == (core._stage1_x, cards._stage1_mark)


def test_change_candidates_anchor_on_action_letters_not_the_left_status_icons(monkeypatch):
    ops = card_ops
    image = np.zeros((1280, 720, 3), np.uint8)
    # DMM 12/26, step 211. All three green effect icons also matched T.
    letters = [(214, 947), (352, 946), (491, 947)]
    icons = [(169, 943), (308, 943), (446, 943)]
    marks = [SimpleNamespace(rect=SimpleNamespace(x1=x, y1=y)) for x, y in letters]
    monkeypatch.setattr(vision, '_marks', lambda *_: sorted(letters + icons))
    monkeypatch.setattr(ops, 'find_card_marks', lambda *_: marks)
    monkeypatch.setattr(ocr, 'ocr_boxes', lambda *_: [])
    monkeypatch.setattr(vision, 'match_grid_card', lambda _: None)
    with _hiro_card_changes():
        fields = vision.read_change_candidates(image)
        assert [row['center'] for row in fields['candidates']] == [[223, 899], [361, 898], [500, 899]]
        assert ops._stage1_mark(marks, 1, fields['candidates'][1]['center'][0]) is marks[1]
        assert vision._marks(image, vision.LIST_VIEW) == sorted(letters + icons)
    assert vision._marks(image, vision.CHANGE1_MARKS) == sorted(letters + icons)


@pytest.mark.parametrize("action", ["pick", "reroll", "wait"])
def test_chinai_change_uses_the_last_accepted_offer_at_dispatch(monkeypatch, action):
    from agent.route import chinai77_execution as execution
    from agent.production.produce import hif

    page = "SKILL_CARD_CHANGE_1"

    class Core(execution.ChinaiPages, HifCore):
        def _exchange_grid(self, start):
            assert action == 'pick'
            return None, True  # Stop after the offer. Stage two has its own receipt test.

    calls = []
    draws = []

    def block(_page, reason):
        assert _page == page
        raise ValueError(reason)

    advisor = SimpleNamespace(strict=True, planned={}, blocked=block, change_controls=())
    campaign = object.__new__(Core)
    campaign._rerolls_this_page = 0
    def observe(*, scene):
        assert scene == page
        row = (dict(index=2, card_id='new', center=[500, 899]) if draws
               else dict(index=0, card_id='old', center=[220, 899]))
        draws.append(row)
        campaign.s.state.page_fields = dict(candidates=[row])
        return SimpleNamespace(fields=campaign.s.state.page_fields)

    campaign.s = SimpleNamespace(state=SimpleNamespace(page_fields={}), observe=observe,
                                 verify=lambda selected, **kw: contracts.ExecutionResult(selected, True),
                                 record=lambda *a, **kw: None)
    picks = iter([0, 2])

    def decide(scene, state):
        assert scene == page and state is campaign.s.state
        if action == "wait":
            return contracts.Decision(contracts.Action(contracts.ActionKind.WAIT, {}))
        args = {"pick_index": next(picks)}
        if action == "reroll":
            args["change_control"] = action
        advisor.planned[scene] = contracts.Action(contracts.ActionKind.CHANGE_CARD, args)
        return contracts.Decision(advisor.planned[scene], plugin=execution.PROFILE)

    campaign.deciders = SimpleNamespace(decide=decide)
    monkeypatch.setattr(hif, 'sleep', lambda _: None)
    monkeypatch.setattr(card_ops, 'change_stage1', lambda _, pick, *, x: calls.append(x))
    monkeypatch.setattr(execution, "current_campaign", lambda: advisor)
    monkeypatch.setattr(execution, "_dispatch_change_control", lambda _, d: calls.append(d.action.args["change_control"]))
    if action == "wait":
        with pytest.raises(ValueError, match="当前换牌指令已变化"):
            campaign.on_skill_card_change(stage=1)
        assert not calls
    else:
        campaign.on_skill_card_change(stage=1)
        assert [row['index'] for row in draws] == [0, 2, 2]
        assert calls == (["reroll"] if action == "reroll" else [500])
    assert advisor.change_controls == ()
    assert campaign.deciders.decide is decide
    assert not advisor.planned
