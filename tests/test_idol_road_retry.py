"""Exercise the actual free-retry handler with simulated screen and controller input."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from agent.live_decision import hiro_runtime, idol_road_maa


class RetryScreen(SimpleNamespace):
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
