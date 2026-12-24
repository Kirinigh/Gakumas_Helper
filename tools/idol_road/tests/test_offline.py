"""Use pinned game data and the local workers. No controller, screenshots or user profiles."""

from contextlib import closing

import pytest

from tools.idol_road import manage, library_bridge
from agent.idol_road_search import seedlock
from agent.idol_road_search.stage import catalog
from agent.idol_road_search.store import Archive
from agent.idol_road_search.engine import Move, TowerEngine
from tools.idol_road.tests.test_stages import synthetic_formations


def test_archive_uses_short_labels_in_master_order():
    data = library_bridge.definitions()
    cards = {(card["id"], card["grade"]): card for card in data["cards"]}
    master = catalog().master
    assert len(cards) == len(master.rows("ProduceCard"))
    assert len(data["items"]) == len(master.rows("ProduceItem"))
    for card in master.rows("ProduceCard"):
        choices = cards[card["id"], card["upgradeCount"]]["choices"]
        assert [choice["id"] for choice in choices] == card["produceCardCustomizeIds"]
        assert len({choice["name"] for choice in choices}) == len(choices)
        assert all(" pt" not in choice["name"] and not choice["name"].startswith("定制 ") for choice in choices)
    ordered = cards["p_card-01-men-2_036", 1]["choices"]
    assert [choice["name"] for choice in ordered] == ["コスト値-", "好調+", "パラメータ追加"]
    equal = cards["p_card-02-men-3_004", 1]["choices"]
    assert [choice["name"] for choice in equal] == ["好印象+", "好印象分パラメータ追加"]
    review = cards["p_card-02-men-2_056", 1]["choices"]
    assert [choice["name"] for choice in review] == ["やる気+", "好印象+"]
    assert review[1]["id"].endswith("review_add-3")
    for grade in (2, 3):
        assert cards["p_card-02-men-2_056", grade]["choices"] == review
    twins = next(card for card in data["cards"] if card["name"] == "切磋琢磨+")
    assert "保留" in twins["choices"][0]["name"] and "手牌" in twins["choices"][1]["name"]


def test_customization_uses_master_levels_for_each_branch():
    from agent.idol_road_search.setup import _card

    face = next(row for row in catalog().master.rows("ProduceCard")
                if row["id"] == "p_card-01-men-2_036" and row["upgradeCount"] == 1)
    card = dict(id=face["id"], upgrade_count=1,
                customizes=[dict(id=key, customize_count=1) for key in face["produceCardCustomizeIds"]])
    assert _card(0, card)[0]["customizeCount"] == 3
    card["customizes"][-1]["customize_count"] = 99
    with pytest.raises(ValueError, match="定制次数无效"):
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


@pytest.mark.parametrize("drop_complete", [False, True])
def test_cached_search_verifies_endgame_and_preserves_checkpoint(tmp_path, monkeypatch, drop_complete):
    from contextlib import nullcontext

    from agent.idol_road_search import worker, workflow
    from agent.idol_road_search.options import Options

    doc = next(row for row in synthetic_formations()
               if row["tower_id"] == "tower_001-fktn" and row["layer"] == 11
               and row["mechanic"] == "exam_card_play_aggressive")
    engine, seed, day = TowerEngine(doc), 8765432, "synthetic"
    state = engine.open(seed)
    moves = []
    while not state.ended:
        moves.append(Move(("end",)))
        state, _ = engine.advance(state, moves[-1])
    previous = engine.finish(state, moves)
    prefix = engine.verify(seed, previous)

    def archive(profile):
        return Archive(profile, root=tmp_path, clock=lambda: day)

    with closing(archive(1)) as store:
        deck = store.save(doc)
        store.lock(deck, day, seed)
        store.publish(deck, day, seed, "score", previous, engine)
        store.checkpoint(deck, day, {"phase": "play", "in_flight": True})
        checkpoint = store.checkpoint_info()

    events, summaries = worker.events, []

    def observed(request, **kwargs):
        if request["command"] != "search":
            yield from events(request, **kwargs)
            return
        assert request["seed"] == seed and request["budget"]["previous"] == prefix
        for event in events(request, **kwargs):
            if event["event"] == "complete":
                summaries.append(event)
                if drop_complete:
                    continue
            yield event

    monkeypatch.setattr(workflow, "tower_game_day", lambda: day)
    monkeypatch.setattr(workflow, "Archive", archive)
    monkeypatch.setattr(worker, "events", observed)
    options = Options("search", deck=deck.id, seconds=2, threads=2)
    with pytest.raises(ValueError, match="未取得完整搜索结果") if drop_complete else nullcontext():
        workflow.run_task(options, lambda: pytest.fail("unexpected controller"), lambda: False, lambda _: None)

    summary, = summaries
    assert summary["tail_nodes"] > 0
    with closing(archive(1)) as store:
        best = store.best(deck, day, seed, "score")
        assert previous.score <= best.score == summary["score"]
        assert store.checkpoint_info() == checkpoint
        TowerEngine(doc).verify(seed, best)
