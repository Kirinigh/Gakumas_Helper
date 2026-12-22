"""Execute upstream shop decisions offline, without a real controller."""

import sys
import json
import importlib.util
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def shop(monkeypatch):
    for name, value in {
        "utils": SimpleNamespace(logger=Mock()),
        "maa.context": SimpleNamespace(Context=object),
        "maa.custom_action": SimpleNamespace(CustomAction=type("Action", (), {"RunArg": object})),
        "maa.agent.agent_server": SimpleNamespace(AgentServer=SimpleNamespace(custom_action=lambda _: lambda cls: cls)),
    }.items():
        monkeypatch.setitem(sys.modules, name, value)
    spec = importlib.util.spec_from_file_location("coin_gacha_shop", ROOT / "agent/custom/action/shop.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    return module


def _page(*rows):
    """Use the title and template coordinates from a normalized 720x1280 frame."""
    titles = []
    buttons = []
    balances = {}
    for title, y, values in rows:
        titles.append(SimpleNamespace(box=[78, y - 115, 260, 30], text=title))
        buttons.append(SimpleNamespace(box=[266, y - 33, 191, 66]))
        balances[(293, y + 34, 158, 34)] = values
    return SimpleNamespace(shape=(1280, 720, 3), titles=titles, buttons=buttons, balances=balances)


def _context(enabled, *frames):
    controller = Mock()
    controller.post_screencap.return_value.wait.return_value.get.side_effect = frames
    controller.post_click.return_value.wait.return_value.succeeded = True

    def recognize(name, frame, pipeline_override=None):
        if name == "ShoppingCoinGachaBuy":
            results = frame.titles
        elif name == "ShoppingCoinButton":
            results = frame.buttons
        else:
            assert name == "ShoppingCoinGachaCount"
            roi = tuple(pipeline_override[name]["roi"])
            values = frame.balances[roi]
            if values is None:
                return None
            results = [SimpleNamespace(text=value) for value in values]
        return SimpleNamespace(hit=bool(results), filtered_results=results)

    nodes = {f"ShoppingCoinGacha{key}Gacha" for key in enabled}
    return SimpleNamespace(
        tasker=SimpleNamespace(controller=controller, stopping=False),
        get_node_data=lambda name: {"enabled": name in nodes},
        run_recognition=Mock(side_effect=recognize),
        run_task=Mock(return_value=SimpleNamespace(status=SimpleNamespace(succeeded=True))),
    )


@pytest.mark.parametrize("enabled", [{"Friend"}, {"Sense"}, {"Friend", "Sense"}, set()])
def test_gacha_reordered_currencies(shop, enabled):
    # 2026-12-16: header reads 0/470/1/24. The actual friend and sense balances are 24 and 0.
    frame = _page(("フレンドガシャ（毎", 674, ["所持", "24"]), ("センスガシャ（毎月", 1113, ["所持", "0"]))
    context = _context(enabled, frame, frame)
    assert shop.ShoppingCoinGachaAuto().run(context, None)
    if "Friend" in enabled:
        context.tasker.controller.post_click.assert_called_once_with(361, 674)
        context.run_task.assert_called_once_with("ShoppingCoinGachaDecide")
    else:
        context.tasker.controller.post_click.assert_not_called()
        context.run_task.assert_not_called()
    assert sum(call.args[0] == "ShoppingCoinGachaCount" for call in context.run_recognition.call_args_list) == len(enabled)


@pytest.mark.parametrize("activity", [False, True])
@pytest.mark.parametrize("count,enabled,buys", [(9, True, 0), (10, True, 1), (1000, True, 1), (1000, False, 0)])
def test_gacha_quantity_selection_and_duplicate_titles(shop, activity, count, enabled, buys):
    friend = ("好友扭蛋", 1050 if activity else 610, ["持有", f"{count:,}"])
    frame = _page(("活动期限", 610, ["持有999"]), friend) if activity else _page(friend)
    frame.titles.append(frame.titles[-1])
    context = _context({"Friend"} if enabled else set(), frame)
    assert shop.ShoppingCoinGachaAuto().run(context, None)
    assert context.tasker.controller.post_click.call_count == buys
    assert context.run_task.call_count == buys
    if buys:
        context.tasker.controller.post_click.assert_called_once_with(361, friend[1])
        context.run_task.assert_called_once_with("ShoppingCoinGachaDecide")
    assert sum(call.args[0] == "ShoppingCoinGachaCount" for call in context.run_recognition.call_args_list) == int(enabled)


@pytest.mark.parametrize("values", [None, [], ["24"], ["1回10"], ["所持", "0/1"], ["所持", "1", "10"], ["所持", "1,2"], ["所持", "??"]])
def test_gacha_failed_quantity_recognition_never_clicks(shop, values):
    context = _context({"Friend"}, _page(("フレンドガシャ", 674, values)))
    assert shop.ShoppingCoinGachaAuto().run(context, None)
    context.tasker.controller.post_click.assert_not_called()
    context.run_task.assert_not_called()


@pytest.mark.parametrize("problem", ["missing", "conflict", "duplicate", "clipped", "unrelated", "off_center"])
def test_gacha_unconfirmed_pair_never_clicks_or_scrolls(shop, problem):
    frame = _page(("好友扭蛋", 674, ["所持24"]))
    if problem == "missing":
        frame.buttons.clear()
    elif problem == "conflict":
        frame.titles.append(SimpleNamespace(box=[78, 555, 160, 30], text="感性扭蛋"))
    elif problem == "duplicate":
        frame = _page(("好友扭蛋", 674, ["持有24"]), ("好友扭蛋", 1113, ["持有24"]))
    elif problem == "clipped":
        frame.shape = (725, 720, 3)
    elif problem == "off_center":
        frame.buttons[0].box[0] = 10
    else:
        frame.titles[0].box[1] = 360
    context = _context({"Friend"}, frame)
    assert shop.ShoppingCoinGachaAuto().run(context, None)
    context.tasker.controller.post_click.assert_not_called()
    context.run_task.assert_not_called()


def test_gacha_refreshes_after_purchase_and_skips_consumed_pool(shop):
    first = _page(("期限", 600, ["所持24"]), ("好友扭蛋", 1040, ["持有100"]))
    first.titles[0].box[1] += 32  # Expiration text sits on the line below the event title.
    second = _page(("期限", 610, ["所持24"]), ("好友扭蛋", 1050, ["持有１，０００"]))
    context = _context({"Activity", "Friend"}, first, second)
    assert shop.ShoppingCoinGachaAuto().run(context, None)
    assert [call.args for call in context.tasker.controller.post_click.call_args_list] == [(361, 600), (361, 1050)]
    assert [call.args[0] for call in context.run_task.call_args_list] == ["ShoppingCoinGachaDecide"] * 2


def test_gacha_scroll_and_missing_target_are_bounded(shop):
    first = _page(("好友扭蛋", 674, ["持有24"]))
    second = _page(("ロジックガシャ", 800, ["所持", "8"]))
    third = _page(("アノマリーガシャ", 880, ["所持", "12"]))
    context = _context({"Logic", "Anomaly"}, first, second, third)
    assert shop.ShoppingCoinGachaAuto().run(context, None)
    context.tasker.controller.post_click.assert_called_once_with(361, 880)
    assert [call.args[0] for call in context.run_task.call_args_list] == ["ShoppingNextPage"] * 2 + ["ShoppingCoinGachaDecide"]
    context = _context({"Anomaly"}, first, first, first)
    assert shop.ShoppingCoinGachaAuto().run(context, None)
    context.tasker.controller.post_click.assert_not_called()
    assert [call.args[0] for call in context.run_task.call_args_list] == ["ShoppingNextPage"] * 2


@pytest.mark.parametrize("failure", ["stopping", "click", "after_click", "confirmation", "scroll"])
def test_gacha_does_not_repeat_after_failure(shop, failure):
    frame = _page(("好友扭蛋", 674, ["所持24"]), ("感性扭蛋", 1113, ["所持20"]))
    context = _context({"Logic"} if failure == "scroll" else {"Friend", "Sense"}, frame)
    controller = context.tasker.controller
    if failure == "stopping":
        context.tasker.stopping = True
    elif failure == "click":
        controller.post_click.return_value.wait.return_value.succeeded = False
    elif failure == "after_click":
        def stop():
            context.tasker.stopping = True
            return SimpleNamespace(succeeded=True)

        controller.post_click.return_value.wait.side_effect = stop
    else:
        context.run_task.return_value = None
    assert shop.ShoppingCoinGachaAuto().run(context, None) is (failure == "stopping")
    assert controller.post_click.call_count == int(failure in {"click", "after_click", "confirmation"})
    assert context.run_task.call_count == int(failure in {"confirmation", "scroll"})


def test_shop_task_entry_resolves_to_resource():
    task = json.loads((ROOT / "assets/tasks/shopping.json").read_text(encoding="utf-8"))
    pipeline = json.loads((ROOT / "assets/resource/base/pipeline/ShoppingCoinGacha.json").read_text(encoding="utf-8"))
    assert task["task"][0]["entry"] in pipeline
    assert "已兑换" not in pipeline["ShoppingDailyCoinGachaController"]["focus"]["Node.Action.Succeeded"]
    assert "expected" not in pipeline["ShoppingCoinGachaCount"]  # Keep the label as well as the digits.
