"""Exercise the actual free-retry handler with simulated screen and controller input."""

import json
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import hiro_runtime, idol_road_maa
from agent.live_decision.idol_road_navigation import tower_exam_menu, tower_exam_retry, sample_retry_target


class RetryScreen(SimpleNamespace):
    confirm_sample_retry = idol_road_maa.IdolRoadMaaBattle.confirm_sample_retry
    enter_formation_retry = idol_road_maa.IdolRoadMaaBattle.enter_formation_retry


@pytest.fixture
def battle():
    if not hiro_runtime.hiro_runtime_root().is_dir():
        pytest.skip("requires the pinned Hiro runtime")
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


@pytest.mark.parametrize("cost", ["ジュエル", "アイテム", "チケット", "回数"])
def test_cost_before_selection(battle, cost):
    battle.ocr.return_value = rows("ステージを再挑戦" + cost)
    with pytest.raises(ValueError, match="idol_road_retry_dialog_shows_cost"):
        idol_road_maa.IdolRoadMaaBattle.enter_same_formation_retry(battle)
    battle.click.assert_not_called()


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
    frame_class = hiro_runtime.hiro_module("runtime.frame").Frame
    monkeypatch.setattr(frame_class, "dialog", property(lambda self: data))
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
    battle.click.side_effect = [101, 102]
    assert battle.confirm_sample_retry(rebuild=rebuild, check=check) == 102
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


@pytest.mark.parametrize("rebuild", [False, True])
@pytest.mark.parametrize(("ok_job", "error"), [(None, "缺少点击回执"), (111, "回执重复"), (101, "菜单回执重复")])
def test_missing_or_reused_retry_receipt_stops_the_current_action(battle, monkeypatch, rebuild, ok_job, error):
    guard = hiro_runtime.hiro_module("runtime.frame").Frame
    data = dict(kind="retry_confirm", title="再挑戦確認", body="ステージを再挑戦しますか？進行中のデータは破棄されます")
    monkeypatch.setattr(guard, "dialog", property(lambda _: data))
    frame, contents = sample_dialog()
    if not rebuild:
        frame[1030:1044, 76:89] = 255
        frame[1030:1044, 382:396] = (0, 122, 255)
    battle.algorithm = "recorded"
    battle.loadout = SimpleNamespace(overview=SimpleNamespace(layer=8), idol=SimpleNamespace(idol_card_id="idol-A"))
    battle.target.return_value = (388, 1142, 173, 40)
    battle.capture = lambda: frame
    battle.ocr.return_value = contents
    battle.click.side_effect = [111, ok_job]
    battle.poll = lambda reader, purpose: reader(frame) or reader(frame)
    with pytest.raises(ValueError, match=error):
        battle.confirm_sample_retry(rebuild=rebuild, check=Mock(), menu_jobs=(101, 102))
    assert battle.click.call_count == 2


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


def test_sample_retry_ignores_only_background_rewards(monkeypatch):
    from agent.live_decision.hiro_maa_exam import _check_sample_retry

    frame, contents = sample_dialog()
    dialog = dict(kind="retry_confirm", title="再挑戦確認", body="ステージを再挑戦しますか？進行中のデータは破棄されます")
    screen = SimpleNamespace(img=frame, dialog=dialog)
    monkeypatch.setattr(hiro_runtime.hiro_module("runtime.guard"), "word_at", lambda *_: "OK")
    extra = SimpleNamespace(text="チケットを消費", box=(112, 750, 166, 24))
    host = SimpleNamespace(algorithm="recorded", target=Mock(return_value=(388, 1142, 173, 40)),
                           ocr=Mock(return_value=[*contents, extra]))
    _check_sample_retry(host, screen, (474, 1162), rebuild=True, confirm=True)
    extra.box = (112, 1112, 166, 24)
    for text in ("チケットを消費", "コイン 10", "10 pt", "×150", "× １５０"):
        extra.text = text
        with pytest.raises(ValueError, match="消耗"):
            _check_sample_retry(host, screen, (474, 1162), rebuild=True, confirm=True)


@pytest.mark.parametrize("jobs", [(True,), (None,), (11, 11), (11, 0), (11, False)])
def test_sample_retry_requires_separate_menu_receipts(jobs):
    host = SimpleNamespace(click=Mock(side_effect=jobs), poll=Mock(return_value=(30, 42)),
                           check_screen_retry_budget=Mock(), confirm_sample_retry=Mock())
    with pytest.raises(ValueError, match="回执"):
        idol_road_maa.IdolRoadMaaBattle.retry_from_exam(host, 8, rebuild=False, check=Mock())
    assert host.click.call_count == len(jobs)
    host.confirm_sample_retry.assert_not_called()
