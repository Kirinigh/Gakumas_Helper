"""Offline boundaries of the tower-only controller and the shared exam host."""

from types import SimpleNamespace
from collections import defaultdict
from unittest.mock import Mock

import pytest

from agent.live_decision import hiro_maa_exam as exam
from tests.test_idol_road_retry import sample_dialog
from agent.live_decision.high_score import gkms_master_forms as forms
from agent.live_decision.hiro_runtime import hiro_module
from agent.live_decision.idol_road_maa import IdolRoadMaaBattle, read_exam_card_catalog
from agent.live_decision.idol_road_battle import _wire_card
from agent.live_decision.idol_road_native import NativeTowerRules, TowerCardCatalog
from agent.live_decision.high_score.contracts import PlanType
from agent.live_decision.high_score.tower_gnrpa import load_native_tower
from agent.live_decision.high_score.policy_factory import supports_native_policy


def test_native_index_reads_hiro_rows_without_enabling_native_simulation(monkeypatch):
    monkeypatch.setenv("GAKUMAS_EXAM_NATIVE", "0")
    forms._by_name.cache_clear()
    try:
        cards, drinks = forms._by_name(True)
        table = hiro_module("bench_bridge.tower").master()
        expected_cards, expected_drinks = defaultdict(list), defaultdict(list)
        for row in table.rows("ProduceCard"):
            expected_cards[forms._card_title(row["name"]), row["planType"], row["upgradeCount"]].append(row)
        for row in table.rows("ProduceDrink"):
            expected_drinks[row["name"], row["planType"]].append(row["id"])
        assert cards == expected_cards and drinks == expected_drinks
        with pytest.raises(ValueError, match="rust_backend_disabled"):
            load_native_tower()
        with pytest.raises(ValueError, match="rust_backend_disabled"):
            NativeTowerRules(SimpleNamespace(cards={}), None, items={})
    finally:
        forms._by_name.cache_clear()


@pytest.mark.parametrize("plan", tuple(PlanType))
def test_read_only_catalog_preserves_native_order_and_matches_free_card_alias(monkeypatch, plan):
    monkeypatch.setenv("GAKUMAS_EXAM_NATIVE", "0")
    kernel = SimpleNamespace(cards=read_exam_card_catalog(plan, native=True))
    catalog = TowerCardCatalog(kernel)
    expected = {}
    for local, card in kernel.cards.items():
        form = _wire_card(kernel, local, card.name.endswith("+"), native=True)
        expected.setdefault(form, []).append(local)
    assert catalog.cards == expected
    assert catalog.cards["p_card-00-sup-2_028", 0] == ["242"]
    assert catalog.cards["p_card-00-sup-2_028", 1] == ["243"]
    assert not hasattr(catalog, "open")
    assert issubclass(NativeTowerRules, TowerCardCatalog)


def test_replay_does_not_register_a_global_strategy():
    for cultivation in (False, True):
        assert not supports_native_policy("recorded", cultivation=cultivation)
        assert supports_native_policy("uinet-2.1", cultivation=cultivation)
    assert supports_native_policy("rust-gnrpa")
    assert not supports_native_policy("rust-gnrpa", cultivation=True)


@pytest.mark.parametrize("job", [None, 0, -1, True, False, "7", object(), Mock(),
                                 SimpleNamespace(job_id=7, succeeded=False),
                                 SimpleNamespace(job_id=7, succeeded=1),
                                 SimpleNamespace(job_id=True, succeeded=True)])
def test_unverified_job_cannot_advance_a_sample_or_replay(job):
    with pytest.raises(ValueError, match="缺少点击回执"):
        exam.confirmed_tower_job(job)


def test_verified_job_preserves_the_maa_id():
    assert exam.confirmed_tower_job(107) == 107
    assert exam.confirmed_tower_job(SimpleNamespace(job_id=207, succeeded=True)) == 207


@pytest.fixture
def sample(monkeypatch):
    image, rows = sample_dialog()
    dialog = dict(kind="retry_confirm", title="再挑戦確認", danger=True,
                  body="ステージを再挑戦しますか？進行中のデータは破棄されます")
    monkeypatch.setattr(hiro_module("runtime.frame").Frame, "dialog", property(lambda _: dialog))
    guard = hiro_module("runtime.guard")
    word = Mock(return_value=None)
    monkeypatch.setattr(guard, "word_at", word)
    host = SimpleNamespace(
        algorithm="recorded", native_session=None, native_rules=None, guard_tower_controls=True,
        check_screen_retry_budget=Mock(), click=Mock(side_effect=(101, 102)), capture=Mock(return_value=image),
        target=Mock(return_value=(388, 1142, 173, 40)), ocr=Mock(return_value=rows),
    )
    return host, dialog, rows, word


OPTION = (187, 1035)
CONFIRM = (474, 1162)


def test_sample_retry_only_one_ordered_pair_and_restores_original_dispatch(sample):
    host, _, rows, _ = sample
    dispatch = host.click
    rows.append(SimpleNamespace(text="チケット", box=(40, 720, 130, 20), score=1.))
    with exam.guarded_sample_retry(host, True):
        assert host.click(OPTION, purpose="retry-rebuild-formation") == 101
        assert host.click(CONFIRM, purpose="retry-confirm") == 102
        saved = host.click
        with pytest.raises(ValueError, match="步骤"):
            host.click(CONFIRM, purpose="retry-confirm")
    assert host.click is dispatch
    with pytest.raises(ValueError, match="步骤"):
        saved(OPTION, purpose="retry-rebuild-formation")
    assert dispatch.call_count == 2 and host.capture.call_count == 2


@pytest.mark.parametrize("word", ["ジュエル", "チ ケット", "回　数", "アイテム", "課金", "リタイア", "購入", "破棄", "有償"])
@pytest.mark.parametrize("where", ["footer", "point", "body"])
def test_sample_retry_reads_cost_at_point_and_below_the_white_sheet(sample, word, where):
    host, dialog, rows, word_at = sample
    dispatch = host.click
    with exam.guarded_sample_retry(host, True):
        host.click(OPTION, purpose="retry-rebuild-formation")
        if where == "footer":
            rows.append(SimpleNamespace(text=word, box=(334, 1184, 114, 32), score=1.))
        elif where == "point":
            word_at.return_value = word
        else:
            dialog["body"] += word
        with pytest.raises(ValueError, match="未点击"):
            host.click(CONFIRM, purpose="retry-confirm")
    assert host.click is dispatch
    dispatch.assert_called_once()
    if where == "footer":
        _, y, _, h = host.ocr.call_args.kwargs["roi"]
        assert y + h >= 1216


@pytest.mark.parametrize("case", ["ordinary", "native", "wrong-order", "radio", "unverified", "repeat", "budget"])
def test_sample_guard_rejects_foreign_or_unverified_retry(sample, case):
    host, _, _, _ = sample
    dispatch = host.click
    if case == "ordinary":
        host.algorithm = "uinet-2.1"
    if case == "native":
        host.native_session = object()
    if case == "budget":
        host.check_screen_retry_budget.side_effect = ValueError("wrong owner")
    if case == "unverified":
        dispatch.side_effect = (None, 102)
    if case == "repeat":
        dispatch.side_effect = (101, 101)
    with pytest.raises(ValueError):
        with exam.guarded_sample_retry(host, True):
            if case == "wrong-order":
                host.click(CONFIRM, purpose="retry-confirm")
            host.click((505, 1036) if case == "radio" else OPTION, purpose="retry-rebuild-formation")
            host.click(CONFIRM, purpose="retry-confirm")
    assert host.click is dispatch
    assert dispatch.call_count == {"unverified": 1, "repeat": 2}.get(case, 0)


@pytest.mark.parametrize("authorized", [False, True])
def test_guarded_retry_keeps_maa_controller_authorization(sample, authorized):
    host, _, rows, _ = sample
    image = host.capture()
    jobs = iter((301, 302))
    shot = SimpleNamespace(succeeded=True, get=lambda: image)
    shot.wait = lambda: shot

    def click(*_):
        job = SimpleNamespace(succeeded=True, job_id=next(jobs))
        job.wait = lambda: job
        return job

    controller = SimpleNamespace(post_click=Mock(side_effect=click), post_screencap=lambda: shot)
    verify = Mock(return_value=authorized)
    battle = IdolRoadMaaBattle(SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=controller)),
                               verify, log=Mock())
    battle.guard_tower_controls = True
    battle.algorithm = "recorded"
    battle.ocr = Mock(return_value=rows)
    battle.check_screen_retry_budget = Mock()
    battle.target = host.target
    with exam.guarded_sample_retry(battle, True):
        if authorized:
            assert battle.click(OPTION, purpose="retry-rebuild-formation") == 301
            assert battle.click(CONFIRM, purpose="retry-confirm") == 302
        else:
            with pytest.raises(ValueError):
                battle.click(OPTION, purpose="retry-rebuild-formation")
    assert controller.post_click.call_count == (2 if authorized else 0)
    assert verify.called
