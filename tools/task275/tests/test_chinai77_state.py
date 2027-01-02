import json

import pytest

from agent.route.chinai77_state import ChinaiState

IDOL = "i_card-kcna-3-014"
SUPPORTS = {"s_card-3-0030": 60, "s_card-3-0069": 55, "s_card-2-0007": 50, "s_card-3-0070": 55, "s_card-3-0099": 40, "s_card-3-0064": 60}


@pytest.fixture(scope="module")
def catalogue():
    from agent.production import paths as rule_paths
    rule_paths.prepare_rules()
    from gakumas_exam.master import Master

    master = Master()
    try:
        yield master
    finally:
        master.catalog.db.close()


@pytest.fixture
def tracker(catalogue):
    return ChinaiState(catalogue)


def _opening(tracker):
    from agent.production import contracts

    tracker.bind_formation({
        "idol": {"idol_card_id": IDOL, "level_limit_rank": 6, "potential_rank": 1},
        "account": {"growth_panel": {"produce_growth_panel_sheet-hif-04": 5}},
        "support": {"own": [{"support_card_id": key, "level": level} for key, level in list(SUPPORTS.items())[:5]],
                    "rental": {"support_card_id": "s_card-3-0064", "level": 60}},
        "memory": {"chosen": [
            {"id": "m1", "card_id": "p_card-01-men-1_025", "upgrade": 1, "timing": "start", "abilities": []},
            {"id": "m2", "card_id": "p_card-01-act-2_059", "upgrade": 1, "timing": "start", "abilities": []},
            {"id": "m3", "card_id": "p_card-01-act-2_001", "upgrade": 1, "timing": "mid", "abilities": []},
        ]},
    })
    return contracts.GameState(mode="produce", produce={
        "mode": "produce-007", "step": 1, "stamina": 40, "max_stamina": 40, "produce_point": 230, "star": 30,
        "params": {"Vo": 275, "Da": 355, "Vi": 255}, "growth_permil": {"Vo": 1230, "Da": 1603, "Vi": 1484},
        "drink_capacity": 4, "drinks": [],
    })


def _day(tracker, state):
    return tracker.build(state, stage="selection", page="ACTION_SELECT")


def test_visible_support_item_is_carried_without_inferring_a_use_or_a_future_trigger(tracker, catalogue):
    state = _opening(tracker)
    screen = _day(tracker, state)
    icon = "img_general_pitem_3-140"
    key = "pitem_01-3-140-0"
    unknown = "img_general_pitem_3-322"  # different support, absent from this formation
    assert not tracker.observe_item_icons(screen, [(unknown, 1), (icon, 1), (icon, 2)])
    assert key not in tracker.export_state()["facts"]["items"]
    assert not tracker.observe_item_icons(screen, [(icon, None)])
    assert key in tracker.export_state()["facts"]["items"]
    assert "left" not in tracker.export_state()["deltas"]["support_item_icons"][key]
    assert tracker.observe_item_icons(screen, [(icon, 2)]) == {key: 2}
    assert tracker.observe_item_icons(screen, [(icon, 1)]) == {key: 1}
    assert tracker.observe_item_icons(screen, [(icon, None)]) == {}
    resumed = ChinaiState(catalogue)
    resumed.restore_state(json.loads(json.dumps(tracker.export_state())))
    assert resumed.export_state()["facts"]["support_fired"]["s_card-3-0070"] == [1]
    assert sum(row["id"] == key for row in screen["items"]) == 1
    with pytest.raises(ValueError, match="remaining"):
        resumed.observe_item_icons(screen, [(icon, 2)])
    assert resumed.observe_item_icons(screen, [(icon, 0)]) == {key: 0}
