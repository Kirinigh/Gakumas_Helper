"""Use pinned game data and the local workers. No controller, screenshots or user profiles."""

from contextlib import closing

import pytest

from tools.idol_road import manage, library_bridge
from agent.idol_road_search import seedlock
from agent.idol_road_search.stage import catalog
from agent.idol_road_search.store import Archive
from agent.idol_road_search.engine import Move, TowerEngine
from tools.idol_road.tests.test_stages import synthetic_formations


def test_archive_labels_do_not_trust_the_classification_export_or_local_branch_order():
    data = library_bridge.definitions()
    cards = {(card["id"], card["grade"]): card for card in data["cards"]}
    master = catalog().master
    assert len(cards) == len(master.rows("ProduceCard"))
    assert len(data["items"]) == len(master.rows("ProduceItem"))
    for card in master.rows("ProduceCard"):
        choices = cards[card["id"], card["upgradeCount"]]["choices"]
        assert [choice["id"] for choice in choices] == card["produceCardCustomizeIds"]
        assert len({choice["name"] for choice in choices}) == len(choices)
    ordered = cards["p_card-01-men-2_036", 1]["choices"]
    assert ordered[0]["name"].startswith("减费 2")
    assert ordered[1]["name"].startswith("好调回合增加")
    equal = cards["p_card-02-men-3_004", 1]["choices"]
    assert equal[0]["name"].startswith("好印象增加 3")
    assert equal[1]["name"].startswith("好印象分パラメータ追加")
    twins = next(card for card in data["cards"] if card["name"] == "切磋琢磨+")
    assert "保留" in twins["choices"][0]["name"] and "手牌" in twins["choices"][1]["name"]


def test_customizations_cannot_exceed_shared_budget():
    from agent.idol_road_search.setup import _card

    face = next(row for row in catalog().master.rows("ProduceCard")
                if row["id"] == "p_card-01-men-2_036" and row["upgradeCount"] == 1)
    card = dict(id=face["id"], upgrade_count=1,
                customizes=[dict(id=key, customize_count=1) for key in face["produceCardCustomizeIds"]])
    with pytest.raises(ValueError, match="总次数"):
        _card(0, card)
    card["customizes"].pop()
    assert _card(0, card)[0]["customizeCount"] == 2


def test_synthetic_sampling_and_preview_stay_separate_from_the_daily_record(tmp_path, capsys):
    doc = next(row for row in synthetic_formations()
               if row["tower_id"] == "tower_001-fktn" and row["layer"] == 11
               and row["mechanic"] == "exam_card_play_aggressive")
    assert catalog().validate(doc).config_bound
    engine = TowerEngine(doc)
    seed = 8765432
    state = engine.open(seed)
    samples = []
    for number in range(1, 8):
        samples.append(seedlock.Observation(number, state.frame.attribute, state.frame.hand))
        state, _ = engine.advance(state, Move(("end",)))
    with pytest.raises(seedlock.MoreEvidence):
        seedlock.confirm(engine, samples[:6], 2, lambda: None, print)
    assert seedlock.confirm(engine, samples, 2, lambda: None, print) == [seed]
    with closing(Archive(root=tmp_path, clock=lambda: "synthetic")) as store:
        deck = store.save(doc)
        route = manage.simulate(doc, seed, 1, 2, "score")
        assert store.seed(deck, "synthetic") is None
        assert store.pending("synthetic") is None
        assert not store.db.execute("SELECT * FROM best").fetchall()
        assert "离线假设局" in capsys.readouterr().out
        store.lock(deck, "synthetic", seed)
        store.publish(deck, "synthetic", seed, "score", route, engine)
        manage.preview_saved(store, deck, "score")
        assert f"共 {len(route.moves)} 步" in capsys.readouterr().out
        assert store.best(deck, "synthetic", seed, "score") == route
        assert not store.db.execute("SELECT * FROM results").fetchall()
