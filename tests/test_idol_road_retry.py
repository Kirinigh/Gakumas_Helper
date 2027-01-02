"""Exercise the actual free-retry handler with simulated screen and controller input."""

import json
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import idol_road_maa
from agent.production.runtime import guard
from agent.production.runtime.frame import Frame
from agent.live_decision.live_core.replay import ReplayInputs
from agent.live_decision.idol_road_navigation import tower_exam_menu, tower_exam_retry, sample_retry_target


class RetryScreen(SimpleNamespace):
    confirm_sample_retry = idol_road_maa.IdolRoadMaaBattle.confirm_sample_retry
    enter_formation_retry = idol_road_maa.IdolRoadMaaBattle.enter_formation_retry


@pytest.fixture
def battle():
    image = np.zeros((1280, 720, 3), np.uint8)
    image[640:700, 30:690] = (0, 160, 255)
    image[656:672, 66:150] = 255
    image[700:1100, 27:693] = 255

    def poll(reader, purpose):
        found = reader(image)
        if found is None:
            raise TimeoutError(purpose)
        return found

    return RetryScreen(
        poll=poll, capture=lambda: image, click=Mock(), check_screen_retry_budget=Mock(), ocr=Mock(),
        target=Mock(return_value=(472, 980, 100, 48)),
    )


def rows(body="ステージを再挑戦", option="同じ編成で再挑戦"):
    return [
        SimpleNamespace(text="再挑戦確認", score=1.0, box=(100, 650, 150, 30)),
        SimpleNamespace(text=body, score=1.0, box=(100, 750, 300, 30)),
        SimpleNamespace(text=option, score=1.0, box=(100, 825, 250, 40)),
    ]


def test_retry_same_formation(battle):
    battle.ocr.return_value = rows()
    idol_road_maa.IdolRoadMaaBattle.enter_same_formation_retry(battle)
    assert [call.kwargs["purpose"] for call in battle.click.call_args_list] == ["retry-same-formation", "retry-confirm"]
    battle.check_screen_retry_budget.assert_called_once()


@pytest.mark.parametrize("cost", ["ジュエル", "アイテム", "チケット", "回数", "有償", "課金", "有料", "購入"])
def test_cost_before_selection(battle, cost):
    battle.ocr.return_value = rows("ステージを再挑戦" + cost)
    with pytest.raises(ValueError, match="idol_road_retry_dialog_shows_cost"):
        idol_road_maa.IdolRoadMaaBattle.enter_same_formation_retry(battle)
    battle.click.assert_not_called()


def test_tower_limits_cost_words_to_the_actual_retry(battle):
    from agent.production.runtime.tower import retry_cost
    from agent.live_decision.live_core.maa_exam import _exam_dialog_words

    assert _exam_dialog_words("tower-normal") == ("ジュエル", "アイテム", "チケット", "回数")
    assert _exam_dialog_words("hif-final") == ()
    battle.ocr.return_value = rows("ステージを再挑戦しますか？購入不要")
    idol_road_maa.IdolRoadMaaBattle.enter_same_formation_retry(battle)
    assert battle.click.call_count == 2
    assert retry_cost(dict(title="再挑戦確認", body="有料ではありません")) is None
    assert retry_cost(dict(title="再挑戦確認", body="購入不要、チケット1枚")) == "チケット"
    assert retry_cost(dict(title="再挑戦確認", body="有 料 です")) == "有料"


@pytest.mark.parametrize('title, body, point, block', [
    ('スキルカード', '有償分の表示', 'OK', False),
    ('再挑戦確認', '購入不要', 'OK', False),
    ('再挑戦確認', '有料です', 'OK', True),
    ('再挑戦確認', '購入不要 チケット 1枚', 'OK', True),
    ('再挑戦確認', '有料です', 'キャンセル', False),
    ('スキルカード', '', '購入', True),
])
def test_the_last_refresh_only_checks_charges_on_a_retry_and_keeps_hard_words(monkeypatch, title, body, point, block):
    from agent.live_decision.live_core.maa_exam import _exam_dialog_words

    data = dict(title=title, body=body, danger=False)
    frame = SimpleNamespace(has_dialog=True, dialog=data)
    screen = SimpleNamespace(frame=SimpleNamespace(t=0.), clock=lambda: 1., shot=lambda: frame)
    monkeypatch.setattr(guard, 'word_at', lambda *_: point)
    words = _exam_dialog_words("tower-result")
    if block:
        with pytest.raises(guard.DangerBlocked):
            guard.check_tap(screen, 474, 1162, words)
    else:
        guard.check_tap(screen, 474, 1162, words)


def test_cost_before_confirmation(battle):
    dispatch = battle.click
    battle.ocr.side_effect = lambda *args, **kwargs: rows("ステージを再挑戦ジュエル") if dispatch.called else rows()
    with pytest.raises(ValueError, match="idol_road_retry_dialog_shows_cost"):
        idol_road_maa.IdolRoadMaaBattle.enter_same_formation_retry(battle)
    battle.click.assert_called_once()
    assert battle.click.call_args.kwargs["purpose"] == "retry-same-formation"


def test_missing_same_formation_label(battle):
    battle.ocr.return_value = rows(option="編成して再挑戦")
    with pytest.raises(TimeoutError):
        idol_road_maa.IdolRoadMaaBattle.enter_same_formation_retry(battle)
    battle.click.assert_not_called()


def retry_choices():
    return [*rows(), SimpleNamespace(text="編成して再挑戦", score=1.0, box=(385, 825, 260, 40))]


@pytest.mark.parametrize(("rebuild", "point"), [(True, (515, 845)), (False, (225, 845))])
def test_distinguish_retry_options(battle, rebuild, point):
    battle.ocr.return_value = retry_choices()
    battle.enter_formation_retry(rebuild=rebuild)
    assert [call.args[0] for call in battle.click.call_args_list] == [point, (522, 1004)]
    battle.check_screen_retry_budget.assert_called_once()


@pytest.mark.parametrize("options", [
    rows(),
    rows(option="同じ編成で再挑戦 編成して再挑戦"),
    [*retry_choices(), retry_choices()[-1]],
])
def test_rebuild_never_falls_back_to_same_formation(battle, options):
    battle.ocr.return_value = options
    with pytest.raises(TimeoutError):
        battle.enter_formation_retry(rebuild=True)
    battle.click.assert_not_called()


@pytest.mark.parametrize("second", [rows(), rows("ステージを再挑戦 チケット", "編成して再挑戦")])
def test_rebuild_rechecks_option_and_cost_before_ok(battle, second):
    dispatch = battle.click
    battle.ocr.side_effect = lambda *args, **kwargs: second if dispatch.called else retry_choices()
    with pytest.raises((TimeoutError, ValueError)):
        battle.enter_formation_retry(rebuild=True)
    battle.click.assert_called_once()
    assert battle.click.call_args.kwargs["purpose"] == "retry-rebuild-formation"


def test_exam_menu_requires_all_three_bars():
    image = np.zeros((1280, 720, 3), np.uint8)
    for y in (1187, 1200):
        image[y - 1:y + 2, 636:671] = 255
    assert tower_exam_menu(image) is None
    image[1212:1215, 636:671] = 255
    assert tower_exam_menu(image) == (653, 1200)
    assert tower_exam_menu(image[:640]) is None


def test_menu_retry_distinguishes_adjacent_retire_and_rejects_merged_text():
    frame = np.zeros((1280, 720, 3), np.uint8)
    anchors = [SimpleNamespace(text="最高スコア", box=(223, 1005, 106, 27)),
               SimpleNamespace(text="リタイア", box=(254, 1091, 89, 27))]
    retry = SimpleNamespace(text="再挑戦", box=(431, 1090, 66, 26))
    ocr = Mock(return_value=[*anchors, retry])
    assert tower_exam_retry(frame, ocr) is None
    offsets = np.arange(-20, 21)
    for sign in (-1, 1):
        frame[1216 + offsets, 624 + sign * offsets] = 255
    assert tower_exam_retry(frame, ocr) == (464, 1103)
    for options in ([retry], anchors, [*anchors, retry, retry],
                    [*anchors, SimpleNamespace(text="リタイア 再挑戦", box=(252, 1090, 240, 26))],
                    [*anchors, SimpleNamespace(text="再挑戦", box=(254, 1091, 89, 27))]):
        ocr.return_value = options
        assert tower_exam_retry(frame, ocr) is None


def sample_dialog():
    frame = np.zeros((1280, 720, 3), np.uint8)
    frame[825:889, 27:693] = (0, 160, 255)
    frame[842:858, 66:150] = 255
    frame[894:1160, 27:693] = 255
    frame[1030:1044, 76:89] = (0, 122, 255)
    contents = [
        ("再挑戦確認", (54, 836, 165, 37)), ("ステージを再挑戦しますか？", (53, 924, 306, 24)),
        ("※進行中のデータは破棄されます", (52, 960, 360, 25)),
        ("編成して再挑戦", (100, 1021, 174, 29)), ("同じ編成で再挑戦", (406, 1023, 199, 26)),
    ]
    return frame, [SimpleNamespace(text=text, box=box, score=1.0) for text, box in contents]


@pytest.mark.parametrize('mode', ['ordinary', 'engine', 'sample', 'sample-rebuild'])
@pytest.mark.parametrize('case', ['miss', 'already-changed', 'late', 'unknown', 'lost', 'duplicate',
                                  'miss-twice', 'cost', 'budget', 'both'])
def test_only_an_unchanged_opposite_radio_gets_one_more_option_tap(battle, monkeypatch, mode, case):
    sample = mode.startswith('sample')
    rebuild = mode == 'sample-rebuild'
    image, contents = sample_dialog()
    left, right = image[1030:1044, 76:89], image[1030:1044, 382:396]
    current, target = (right, left) if rebuild else (left, right)
    current[:] = (0, 122, 255)
    target[:] = 255
    if not sample:
        del contents[2]
    body = ''.join(row.text for row in contents[1:])
    dialog = dict(kind='retry_confirm', title='再挑戦確認', body=body, danger=False)
    monkeypatch.setattr(Frame, 'dialog', property(lambda _: dialog))
    monkeypatch.setattr(guard, 'word_at', lambda *_: '')
    clock = SimpleNamespace(now=0.)
    monkeypatch.setattr(idol_road_maa, 'time', SimpleNamespace(monotonic=lambda: clock.now))
    battle.algorithm = 'recorded' if sample else 'gakumas-engine' if mode == 'engine' else 'recommended'
    battle.target.return_value = (388, 1142, 173, 40)
    battle.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    battle.ocr.return_value = contents
    battle.sequence = 0
    sent = []
    reserve = Mock() if mode == 'engine' else None

    def budget():
        if sent and case == 'budget':
            raise ValueError('idol_road_retry_limit_reached')
        if sent and case == 'late':
            current[:] = 255
            target[:] = (0, 122, 255)

    battle.check_screen_retry_budget.side_effect = budget
    if case == 'late':
        monkeypatch.setattr(guard, 'FRESH_S', -1.)

    def capture():
        battle.sequence += 1
        battle.frame_id = f'fixture-{battle.sequence}'
        battle.image = image.copy()
        return battle.image

    def poll(read, purpose):
        for _ in range(12):
            clock.now += .6
            hit = read(battle.capture())
            if hit is not None:
                return hit
        raise TimeoutError(purpose)

    def post(point, *, purpose):
        sent.append(purpose)
        if purpose != 'retry-confirm':
            if case == 'cost':
                contents.append(SimpleNamespace(text='チケット', box=(96, 1080, 112, 20)))
            if case == 'both':
                target[:] = (0, 122, 255)
            if case in ('unknown', 'already-changed') or (len(sent) == 2 and case == 'miss'):
                current[:] = 255
                if case != 'unknown':
                    target[:] = (0, 122, 255)
        if case == 'lost':
            return None
        return 100 if case == 'duplicate' else 100 + len(sent)

    battle.capture, battle.poll, battle.click = capture, poll, post

    def run():
        if sample:
            inputs = ReplayInputs(battle, Mock())
            with inputs.observe('retry'):
                result = battle.confirm_sample_retry(rebuild=rebuild, check=Mock())
            assert inputs.retry_receipt(rebuild, result) == 100 + len(sent)
            assert [tap['purpose'] for tap in inputs.pending['taps']] == sent
        else:
            battle.enter_formation_retry(rebuild=False, reserve=reserve)

    purpose = 'retry-rebuild-formation' if rebuild else 'retry-same-formation'
    if case in ('miss', 'already-changed', 'late'):
        run()
        expected = [purpose] * (2 if case == 'miss' else 1) + ['retry-confirm']
    else:
        with pytest.raises((TimeoutError, ValueError)):
            run()
        expected = [purpose] * (2 if case in ('duplicate', 'miss-twice') else 1)
    assert sent == expected
    if case in ('miss', 'late', 'budget'):
        assert battle.check_screen_retry_budget.call_count == 2
    if reserve is not None:
        assert reserve.call_count == int('retry-confirm' in sent)


def test_sample_confirm_needs_exact_dialog_and_only_requested_radio():
    frame, contents = sample_dialog()

    def target(rebuild, confirm=True):
        return sample_retry_target(frame, Mock(return_value=contents), rebuild=rebuild,
                                   confirm=confirm, ok_box=(388, 1142, 173, 40))

    assert target(False, False) == (505, 1036)
    assert target(True, False) == (187, 1035)
    assert target(True) == (474, 1162)
    assert target(False) is None
    frame[1030:1044, 382:396] = (0, 122, 255)
    assert target(True) is None and target(False) is None
    frame[1030:1044, 76:89] = 255
    assert target(False) == (474, 1162)
    contents[-1].box = (374, 1023, 233, 28)
    assert target(False) == (474, 1162)
    assert target(False, False) == (505, 1037)
    contents.append(SimpleNamespace(text="チケット", box=(150, 990, 100, 24)))
    assert target(False) is None
    contents.pop()
    contents[2].text = "プロデュースデータを破棄します"
    assert target(False) is None


@pytest.mark.parametrize('obscured', ['heading', 'question', 'other-label', 'fragment', 'repeat'])
def test_sample_can_use_a_single_clear_retry_sheet_once(battle, monkeypatch, obscured):
    frame, contents = sample_dialog()
    if obscured == 'fragment':
        contents[2].text = '※進行中のデータは破棄されま'
    elif obscured == 'repeat':
        contents.append(contents[3])
    else:
        del contents[{'heading': 0, 'question': 1, 'other-label': 4}[obscured]]
    # The broad OCR crop did not repeat the warning that the sheet itself shows.
    data = dict(kind='retry_confirm', title=' 再挑 戦確認 ', body='ステージを再挑戦しますか？')
    monkeypatch.setattr(Frame, 'dialog', property(lambda _: data))
    monkeypatch.setattr(guard, 'word_at', lambda *_: '')
    battle.algorithm = 'recorded'
    battle.capture = lambda: frame
    battle.ocr.return_value = contents
    battle.poll = lambda probe, _: probe(frame)
    battle.target.side_effect = [(388, 1142, 173, 40), (388, 1142, 173, 40),
                                 (388, 1142, 173, 40), (402, 1142, 150, 40)]
    battle.click.side_effect = [101, 102]
    battle.confirm_sample_retry(rebuild=True, check=Mock())
    assert [c.args[0] for c in battle.click.call_args_list] == [(187, 1035), (474, 1162)]


@pytest.mark.parametrize("change", ["other-data", "wrong-label", "different-point", "need-cost", "retire"])
def test_retry_warning_is_scoped_to_the_same_sample_and_actual_button(monkeypatch, change):
    from agent.live_decision.live_core.maa_exam import _check_sample_retry

    frame, contents = sample_dialog()
    if change == "other-data":
        contents[2].text = "プロデュースデータを破棄します"
    if change == "wrong-label":
        del contents[3]
    if change == "need-cost":
        contents.append(SimpleNamespace(text="有料", box=(150, 990, 100, 24)))
    obj = SimpleNamespace(img=frame, dialog=dict(kind='retry_confirm', title='再挑戦確認',
                                                 body='進行中のデータは破棄されます'))
    if change == 'retire':
        obj.dialog['kind'] = 'retire'
    h = SimpleNamespace(algorithm='recorded', target=Mock(return_value=(388, 1142, 173, 40)),
                        ocr=Mock(return_value=contents))
    monkeypatch.setattr(guard, 'word_at', lambda *_: '')
    point = (320, 1162) if change == 'different-point' else (474, 1162)
    with pytest.raises(ValueError, match='未点击'):
        _check_sample_retry(h, obj, point, 'retry-confirm', True)


def test_sample_confirmation_has_no_failure_notification():
    pipeline = Path(__file__).resolve().parents[1] / "assets/resource/base/pipeline/IdolRoad.json"
    nodes = json.loads(pipeline.read_bytes())
    sample = nodes["IdolRoadSampleRetryConfirm"]
    failed = nodes["IdolRoadRetryConfirm"]
    assert sample["recognition"] == failed["recognition"]
    assert set(sample) == {"recognition"}
    assert "挑战失败" in failed["focus"]["Node.Recognition.Succeeded"]["content"]


@pytest.mark.parametrize("rebuild", [False, True])
def test_sample_retry_checks_cost_and_selection_on_fresh_frame(battle, monkeypatch, rebuild):
    frame, contents = sample_dialog()
    if not rebuild:
        frame[1030:1044, 76:89] = 255
        frame[1030:1044, 382:396] = (0, 122, 255)
    data = dict(kind="retry_confirm", title="再挑戦確認", body="ステージを再挑戦しますか？進行中のデータは破棄されます")
    monkeypatch.setattr(Frame, "dialog", property(lambda self: data))
    battle.algorithm = "recorded"
    battle.target.return_value = (388, 1142, 173, 40)
    battle.capture = lambda: frame
    battle.ocr.return_value = contents

    def poll(reader, purpose):
        for _ in range(3):
            point = reader(frame)
            if point is not None:
                return point
        raise TimeoutError(purpose)

    battle.poll = poll
    check = Mock()
    battle.confirm_sample_retry(rebuild=rebuild, check=check)
    assert {call.args[0] for call in battle.target.call_args_list} == {"IdolRoadSampleRetryConfirm"}
    assert [call.kwargs["purpose"] for call in battle.click.call_args_list] == [
        "retry-rebuild-formation" if rebuild else "retry-same-formation", "retry-confirm"]
    battle.click.reset_mock()
    for extra in ("チケット", "回数", "有償", "リタイア", "データ破棄"):
        data["body"] = "ステージを再挑戦しますか？進行中のデータは破棄されます" + extra
        with pytest.raises(ValueError, match="未点击"):
            battle.confirm_sample_retry(rebuild=rebuild, check=check)
    battle.click.assert_not_called()



def test_sample_does_not_require_or_create_an_ordinary_floor_attempt():
    host = SimpleNamespace(algorithm="recorded")
    idol_road_maa.IdolRoadMaaBattle.check_screen_retry_budget(host)
    assert not hasattr(host, "_screen_attempt_cache")
    host._screen_attempt_cache = SimpleNamespace(screen_challenge=Mock(return_value={"count": 2}))
    host._screen_retry_limit = 2
    with pytest.raises(ValueError, match="retry_limit_reached"):
        idol_road_maa.IdolRoadMaaBattle.check_screen_retry_budget(host)
    host._screen_attempt_cache.screen_challenge.assert_called_once_with(retry=True)



@pytest.mark.parametrize("footer", [
    [("×キャンセル", (111, 1141, 202, 36))],
    [("X", (115, 1145, 36, 28)), ("キャンセル", (149, 1145, 162, 30))],
])
def test_sample_retry_uses_the_options_not_the_cancel_icon(footer):
    frame, rows = sample_dialog()
    rows[-2].box = (103, 1025, 170, 24)
    rows[-1].box = (375, 1023, 230, 26)
    rows.extend(SimpleNamespace(text=text, box=box) for text, box in footer)
    ocr = Mock(return_value=rows)
    ok = (388, 1142, 173, 40)
    assert sample_retry_target(frame, ocr, rebuild=False, confirm=False, ok_box=ok) == (505, 1036)
    assert sample_retry_target(frame, ocr, rebuild=True, confirm=False, ok_box=ok) == (187, 1037)
    assert sample_retry_target(frame, ocr, rebuild=False, confirm=True, ok_box=ok) is None
    assert sample_retry_target(frame, ocr, rebuild=True, confirm=True, ok_box=ok) == (474, 1162)



def test_sample_retry_uses_the_same_layout_crop_before_dispatch(battle, monkeypatch):
    # The wider fee scan can segment the unselected radio as a separate "O".
    frame, labels = sample_dialog()
    radio = SimpleNamespace(text="O", box=(377, 1027, 32, 20))
    sheet = [*labels, radio]
    layout = list(labels)
    dialog = dict(kind="retry_confirm", title="再挑戦確認", body="ステージを再挑戦しますか？進行中のデータは破棄されます")
    monkeypatch.setattr(Frame, "dialog", property(lambda _: dialog))
    monkeypatch.setattr(guard, "word_at", lambda *_: "")
    battle.algorithm = "recorded"
    battle.capture = lambda: frame
    battle.target.return_value = (388, 1142, 173, 40)
    battle.ocr.side_effect = lambda image, *, roi: sheet if roi[1] + roi[3] == 1240 else layout
    battle.poll = lambda read, purpose: read(frame) or read(frame)
    battle.click.side_effect = [101, 102]
    battle.confirm_sample_retry(rebuild=True, check=Mock())
    assert [c.args[0] for c in battle.click.call_args_list] == [(187, 1035), (474, 1162)]


    assert battle.ocr.called
    assert all(call.kwargs["roi"][1] + call.kwargs["roi"][3] != 1240 for call in battle.ocr.call_args_list)
