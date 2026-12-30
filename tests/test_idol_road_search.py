"""Public fixtures for the optional Tower task. No game, personal loadouts or screenshots."""

import json
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
from datetime import datetime, timezone
from contextlib import closing, nullcontext
from unittest.mock import Mock

import pytest

from agent.idol_road_search import seedlock, workflow, navigation
from agent.idol_road_search.stage import StageCatalog, StageReading, read_parameters
from agent.idol_road_search.store import Archive, fingerprint
from agent.idol_road_search.engine import Face, Move, Route, Selection
from agent.idol_road_search.options import Options
from agent.idol_road_search.playback import choose_slot
from agent.live_decision.idol_road_navigation import tower_game_day


@pytest.fixture
def document():
    return dict(
        layer=2, tower_id="tower_001-test", mechanic="exam_review", idol_card_id="test-1",
        max_stamina=55, starting_stamina=55, exam={"gimmick": "test"}, produce_item_ids=["item"],
        score_bonus_permils={"1": 1100, "2": 1100, "3": 1200},
        produce_cards=[
            dict(id="a", upgrade_count=1, customizes=[dict(id="x", customize_count=1), dict(id="y", customize_count=2)]),
            dict(id="b", upgrade_count=0),
        ],
    )


@pytest.fixture
def store(tmp_path):
    with closing(Archive(root=tmp_path, clock=lambda: "today")) as db:
        yield db


def route(score=100, stars=2):
    return Route(score, stars, (Move(("play", 1), (Selection("copy", ("card-3",)),)), Move(("end",))))


def test_date_boundary_in_utc():
    assert tower_game_day(datetime(2026, 8, 1, 19, 59, tzinfo=timezone.utc)) == "2026-08-01"
    assert tower_game_day(datetime(2026, 8, 1, 20, 0, tzinfo=timezone.utc)) == "2026-08-02"


def test_fingerprint_preserves_deck_order_but_normalizes_customization_order(document):
    other = deepcopy(document)
    other["produce_cards"][0]["customizes"].reverse()
    assert fingerprint(document) == fingerprint(other)
    other["produce_cards"].reverse()
    assert fingerprint(document) != fingerprint(other)


def test_profile_isolation_selection_and_empty_library(store, document, tmp_path):
    first = store.save(document)
    assert store.save(document).id == first.id
    other = store.save(document, name="copy", duplicate=True)
    store.lock(first, "today", 5)
    assert store.seed(other, "today") is None
    store.select(None)
    assert store.selected() is None
    store.select(first.id)
    with closing(Archive(2, root=tmp_path, clock=lambda: "today")) as sibling:
        assert not sibling.list_decks()
    with closing(Archive(1, root=tmp_path, clock=lambda: "today")) as reopened:
        assert reopened.get().id == first.id
    store.delete(first.id)
    assert store.selected() is None
    store.delete(other.id)
    assert not store.list_decks()


def test_only_verified_strict_improvements_are_stored(store, document):
    deck = store.save(document)
    engine = Mock(document=document)
    store.lock(deck, "today", 7)
    assert store.publish(deck, "today", 7, "score", route(), engine) == route()
    for result in (route(95, 3), route(100, 3)):
        assert store.publish(deck, "today", 7, "score", result, engine) == route()
    assert store.publish(deck, "today", 7, "stars", route(99, 3), engine) == route(99, 3)
    assert store.publish(deck, "today", 7, "stars", route(111, 2), engine) == route(99, 3)
    store.lock(deck, "today", 9)
    store.publish(deck, "today", 9, "stars", route(100, 2), engine)
    assert store.publish(deck, "today", 9, "stars", route(99, 3), engine) == route(100, 2)
    assert store.publish(deck, "today", 9, "stars", route(100, 3), engine) == route(100, 2)
    assert store.publish(deck, "today", 9, "stars", route(101, 3), engine) == route(101, 3)
    store.lock(deck, "today", 7)
    store.publish(deck, "today", 7, "score", route(), engine)
    engine.verify.side_effect = ValueError("bad replay")
    with pytest.raises(ValueError, match="bad replay"):
        store.publish(deck, "today", 7, "score", route(250), engine)
    assert store.best(deck, "today", 7, "score") == route()


def test_changed_seed_invalidates_records_and_inflight_writes(store, document):
    deck = store.save(document)
    engine = Mock(document=document)
    store.lock(deck, "today", 4)
    store.publish(deck, "today", 4, "score", route(), engine)
    store.lock(deck, "today", 4)
    assert store.best(deck, "today", 4, "score") == route()
    store.lock(deck, "today", 5)
    assert store.best(deck, "today", 5, "score") is None
    with pytest.raises(ValueError, match="种子"):
        store.publish(deck, "today", 4, "score", route(200), engine)


def test_rename_edit_and_stale_formation(store, document):
    deck = store.save(document)
    store.lock(deck, "today", 123)
    store.checkpoint(deck, "today", {"phase": "sample"})
    renamed = store.edit(deck.id, name="renamed")
    assert store.seed(renamed, "today") == 123
    assert store.pending("today") == (renamed, {"phase": "sample"})
    updated = store.edit(deck.id, document=dict(document, max_stamina=60))
    assert store.seed(updated, "today") is None
    assert store.pending("today") is None
    with pytest.raises(ValueError, match="编成已改变"):
        store.lock(deck, "today", 456)
    with pytest.raises(ValueError, match="指定编号"):
        store.save(document, specified=deck.id)


def test_old_day_cannot_write_or_resume(store, document):
    deck = store.save(document)
    store.lock(deck, "today", 8)
    store.checkpoint(deck, "today", {"phase": "play"})
    store.clock = lambda: "tomorrow"
    with pytest.raises(ValueError, match="04:00"):
        store.publish(deck, "today", 8, "score", route(), Mock(document=document))
    assert store.pending("tomorrow") is None
    assert store.seed(deck, "tomorrow") is None


def test_offline_search_does_not_connect(monkeypatch, store, document):
    store.clock = tower_game_day
    deck = store.save(document)
    store.lock(deck, store.clock(), 17)
    connect = Mock(side_effect=AssertionError("Unexpected controller access"))
    plan = Mock(return_value=route())
    monkeypatch.setattr(workflow, "Archive", lambda _: store)
    monkeypatch.setattr(workflow, "_plan", plan)
    monkeypatch.setattr(workflow, "TowerEngine", Mock())
    workflow.run_task(Options("search"), connect, lambda: False, lambda _: None)
    assert plan.call_args.args[1] == deck
    connect.assert_not_called()


@pytest.mark.parametrize(("mode", "relock", "message"), [
    ("search", False, "重新锁种"),
    ("play", False, "请先搜索"),
    ("play", True, "请先搜索"),
])
def test_missing_cache_stops_before_connecting(monkeypatch, store, document, mode, relock, message):
    store.clock = tower_game_day
    store.save(document)
    monkeypatch.setattr(workflow, "Archive", lambda _: store)
    connect = Mock(side_effect=AssertionError("Unexpected controller access"))
    monkeypatch.setattr(workflow, "TowerEngine", Mock(side_effect=AssertionError("Unexpected simulation")))
    with pytest.raises(ValueError, match=message):
        workflow.run_task(Options(mode, relock=relock), connect, lambda: False, Mock())
    connect.assert_not_called()


@pytest.mark.parametrize("mode", ["search", "auto"])
@pytest.mark.parametrize("new_score", [99, 100, 101])
def test_search_uses_best_verified_cache_for_replay(monkeypatch, store, document, mode, new_score):
    deck = store.save(document)
    engine = Mock(document=document)
    store.lock(deck, "today", 17)
    store.publish(deck, "today", 17, "score", route(100), engine)

    def attempt(*args, previous, publish, **kwargs):
        assert previous == route(100)
        assert kwargs["opening"] == "mixed"
        candidate = route(new_score, 3)
        publish(candidate)
        return candidate

    monkeypatch.setattr(workflow, "search", attempt)
    best = workflow._plan(store, deck, engine, Options(mode, opening="mixed"), "today", Mock(), Mock())
    expected = route(new_score, 3) if new_score > 100 else route(100)
    assert best == expected
    assert store.best(deck, "today", 17, "score") == expected


def test_replay_reads_saved_route_without_search(monkeypatch, store, document):
    deck = store.save(document)
    engine = Mock(document=document)
    store.lock(deck, "today", 21)
    store.publish(deck, "today", 21, "score", route(), engine)
    engine.verify.reset_mock()
    monkeypatch.setattr(workflow, "search", Mock(side_effect=AssertionError("Unexpected search")))
    best = workflow._plan(store, deck, engine, Options("play"), "today", Mock(), Mock())
    assert best == route()
    engine.verify.assert_called_once_with(21, best)


def test_rebind_only_unique_reordered_target():
    a, b = Face("a", 1), Face("b", 0)
    assert choose_slot((a, b), (b, a), 0) == 1
    assert choose_slot((a, a, b), (a, a, b), 1) == 1
    with pytest.raises(ValueError):
        choose_slot((a, a, b), (a, b, a), 0)
    with pytest.raises(ValueError):
        choose_slot((a, b), (b, Face("a", 0)), 0)


@pytest.mark.parametrize("bad", [dict(mode="typo"), dict(layer=-1), dict(seconds=0), dict(profile=0),
                                 dict(threads=65), dict(threads=True), dict(objective="other"),
                                 dict(opening="5"), dict(opening=None)])
def test_invalid_parameters(bad):
    with pytest.raises(ValueError):
        Options(**{"mode": "auto", **bad})


def test_pipeline_is_opt_in_and_localized():
    root = Path(__file__).resolve().parents[1] / "assets"
    interface = json.loads((root / "interface.json").read_bytes())
    pipeline = json.loads((root / "resource/base/pipeline/IdolRoad.json").read_bytes())
    mode = interface["option"]["偶像之路运行模式"]
    assert "IdolRoadSearch" not in pipeline["IdolRoad"]["next"]
    assert mode["default_case"] == "climb"
    cases = {case["name"]: case for case in mode["cases"]}
    assert cases["climb"]["pipeline_override"] == {}
    assert list(cases) == ["climb", "auto"]
    assert cases["auto"]["pipeline_override"]["IdolRoad"]["next"] == ["IdolRoadSearch"]
    scan = pipeline["IdolRoadScanFormation"]
    assert scan["custom_action"] == "IdolRoadSearch"
    assert scan["custom_action_param"]["mode"] == "read"
    assert not scan.get("next")
    assert "偶像之路高分操作" in cases["auto"]["option"]
    execution = interface["option"]["偶像之路高分操作"]
    assert execution["default_case"] == "search" == pipeline["IdolRoadSearch"]["custom_action_param"]["mode"]
    assert interface["option"]["偶像之路重新锁种"]["default_case"] == "No"
    settings = interface["option"]["偶像之路搜索设置"]
    opening = next(item for item in settings["inputs"] if item["name"] == "road_opening")
    assert opening["default"] == pipeline["IdolRoadSearchSettings"]["attach"]["opening"] == "deep"
    assert settings["pipeline_override"]["IdolRoadSearchSettings"]["attach"]["opening"] == "{road_opening}"
    assert [case["name"] for case in execution["cases"]] == ["search", "play", "auto"]
    for entry in execution["cases"]:
        assert entry["option"] == ["偶像之路重新锁种"]
        assert entry["pipeline_override"]["IdolRoadSearch"]["custom_action_param"]["mode"] == entry["name"]
    for locale in ("zh-CN", "zh-Hant"):
        labels = json.loads((root / "lang" / (locale + ".json")).read_bytes())
        assert all(labels[opening[k].removeprefix("$")] for k in ("label", "pattern_msg"))
        for case in [*cases.values(), *execution["cases"]]:
            assert labels[case["label"].removeprefix("$")]


def test_offline_task_uses_saved_deck_id_and_rejects_window_operations():
    nodes = {
        "IdolRoad": {"next": ["IdolRoadSearch"]},
        "IdolRoadSearch": {"custom_action_param": {"mode": "search"}, "attach": {"objective": "stars"}},
        "IdolRoadSearchSettings": {
            "enabled": False,
            "attach": {"layer": 27, "deck": 5, "profile": 7, "seconds": 70, "threads": 8},
        },
        "IdolRoadNavigate": {"custom_action_param": {"idol": "花海咲季"}},
    }
    assert Options.from_offline_task(nodes) == Options("search", "花海咲季", 27, 5, 7, 70, 8, "stars")
    for name in ("mixed", "legacy", "deep"):
        nodes["IdolRoadSearchSettings"]["attach"]["opening"] = name
        assert Options.from_offline_task(nodes).opening == name
    invalid = deepcopy(nodes)
    invalid["IdolRoad"]["next"].append("IdolRoadStart")
    with pytest.raises(ValueError, match="离线任务"):
        Options.from_offline_task(invalid)
    for value in ("false", 0, None):
        invalid = deepcopy(nodes)
        invalid["IdolRoadSearchSettings"]["enabled"] = value
        with pytest.raises(ValueError, match="离线任务"):
            Options.from_offline_task(invalid)
    for mode, relock in (("search", True), ("auto", False), ("play", False), ("read", False)):
        nodes["IdolRoadSearch"]["custom_action_param"]["mode"] = mode
        nodes["IdolRoadSearchSettings"]["enabled"] = relock
        with pytest.raises(ValueError, match="离线任务"):
            Options.from_offline_task(nodes)


def test_normal_and_high_score_share_short_and_expanded_maa_parameters():
    from agent.idol_road_search.options import tower_action_params

    params = {"idol": "花海咲季"}
    node = {"action": {"param": {"custom_action_param": json.dumps(params)}}}
    assert tower_action_params(node) == params
    assert tower_action_params(dict(node, custom_action_param=params)) == params
    assert tower_action_params({"custom_action_param": params}) == params
    with pytest.raises(ValueError, match="不一致"):
        tower_action_params(dict(node, custom_action_param={"idol": "有村麻央"}))


@pytest.mark.parametrize("encoded", [False, True])
def test_high_score_reads_serialized_nodes_and_keeps_nano_parameter_priority(encoded):
    nodes = {
        "IdolRoadSearch": {"attach": {"objective": "stars"}},
        "IdolRoadSearchSettings": {
            "enabled": True,
            "attach": json.dumps({"layer": 27, "deck": 5, "profile": 7, "seconds": 70, "threads": 8}),
        },
        "IdolRoadNavigate": {
            "action": {"param": json.dumps({"custom_action_param": {"idol": "花海咲季"}})},
        },
    }
    context = SimpleNamespace(get_node_data=lambda key: json.dumps(nodes[key]) if encoded else nodes[key])
    argv = SimpleNamespace(custom_action_param='{"mode":"auto"}')
    assert Options.from_maa(context, argv) == Options("auto", "花海咲季", 27, 5, 7, 70, 8, "stars", True)
    nodes["IdolRoadNavigate"]["custom_action_param"] = {"idol": "有村麻央"}
    assert Options.from_maa(context, argv).idol == "有村麻央"


def test_read_normalized_maa_overrides():
    nodes = {
        "IdolRoadSearch": {"attach": {"objective": "stars"}},
        "IdolRoadSearchSettings": {
            "enabled": True,
            "attach": {"layer": 27, "deck": 5, "profile": 7, "seconds": 70, "threads": 8},
        },
        "IdolRoadNavigate": {"action": {"param": {"custom_action_param": {"idol": "花海咲季"}}}},
    }
    context = SimpleNamespace(get_node_data=nodes.get)
    options = Options.from_maa(context, SimpleNamespace(custom_action_param='{"mode":"auto"}'))
    assert options == Options("auto", "花海咲季", 27, 5, 7, 70, 8, "stars", True)
    nodes["IdolRoadSearchSettings"]["attach"]["opening"] = "legacy"
    assert Options.from_maa(context, SimpleNamespace(custom_action_param='{"mode":"auto"}')).opening == "legacy"
    assert Options.from_maa(context, SimpleNamespace(custom_action_param='{"mode":"play"}')).opening == "deep"


@pytest.fixture
def ambiguous_choice_frame():
    import numpy as np

    # A bright background and the two footer colours satisfy the in-battle button probe.
    frame = np.zeros((1280, 720, 3), dtype=np.uint8)
    frame[120:315, 39:689] = 255
    frame[1147:1177, 110:328] = 255
    frame[1148:1177, 391:613] = (0, 160, 255)
    assert navigation.battle_choice_buttons(frame) is not None
    return frame


def test_replay_starts_from_home_despite_choice_colours(monkeypatch, ambiguous_choice_frame):
    frame = ambiguous_choice_frame
    monkeypatch.setattr(navigation, "_home_visible", lambda image: image is frame)
    monkeypatch.setattr(navigation, "catalog", lambda: SimpleNamespace(layers=[("tower", 24)]))
    battle = Mock()
    battle.poll.side_effect = lambda read, purpose: read(frame)
    battle.enter_challengeable_floor.return_value = 84
    assert navigation.navigate(battle, "花海咲季", 24, Mock()) == "formation"
    battle.enter_idol_road.assert_called_once_with("花海咲季")
    battle.enter_challengeable_floor.assert_called_once_with(requested_layer=24, idol="花海咲季")

    frame[580:626, 30:690] = (0, 160, 255)
    frame[592:612, 68:190] = 255
    frame[626:980, 30:690] = 255
    assert navigation.visible_page(battle, frame, "花海咲季") == ("dialog", None)


def test_choice_at_start_requires_card_evidence(monkeypatch, ambiguous_choice_frame):
    frame = ambiguous_choice_frame
    monkeypatch.setattr(navigation, "_home_visible", lambda _: False)
    battle = SimpleNamespace(target=Mock(return_value=None), ocr=Mock(return_value=[]))
    assert navigation.visible_page(battle, frame, "") is None
    frame[399:517, 81:199] = 255
    assert navigation.visible_page(battle, frame, "") == ("choice", None)
    monkeypatch.setattr(navigation, "_home_visible", lambda _: True)
    assert navigation.visible_page(battle, frame, "") == ("entry", None)


def test_mandatory_move_with_disabled_confirm_is_still_a_choice(monkeypatch):
    monkeypatch.setattr(navigation, "battle_choice_buttons", lambda _: (None, None))
    assert navigation.visible_page(Mock(), object(), "") == ("choice", None)


def test_tower_entry_distinguishes_bottom_navigation_from_dialog():
    import numpy as np

    from agent.live_decision.idol_road_navigation import tower_entry_header

    image = np.zeros((1280, 720, 3), dtype=np.uint8)
    image[1231:, 30:690] = (0, 160, 255)
    image[1244:1268, 65:105] = 255
    assert tower_entry_header(image) is None

    image[580:626, 30:690] = (0, 160, 255)
    image[592:612, 68:190] = 255
    image[626:980, 30:690] = 255
    assert tower_entry_header(image) == (580, 626)


def test_target_layer_does_not_skip_a_three_star_floor(monkeypatch):
    from agent.live_decision import idol_road_maa
    from agent.live_decision.idol_road_navigation import FloorOverview

    monkeypatch.setattr(idol_road_maa, "STABLE_GAP", 0)
    read = Mock(return_value=FloorOverview(24, 3, (442, 952)))
    monkeypatch.setattr(idol_road_maa, "read_floor_overview", read)

    def poll(reader, purpose):
        reader(None)
        return reader(None)

    host = SimpleNamespace(ocr=Mock(), target=Mock(), click=Mock(), poll=poll)
    enter = idol_road_maa.IdolRoadMaaBattle.enter_challengeable_floor
    enter(host, requested_layer=24, idol="花海咲季")
    host.click.assert_called_once_with((442, 952), purpose="floor-challenge-24")
    assert read.call_args.kwargs["idol"] == "花海咲季"
    host.click.reset_mock()
    read.return_value = FloorOverview(24, 0, None)
    with pytest.raises(ValueError, match="未解锁"):
        enter(host, requested_layer=24)
    host.click.assert_not_called()


def test_layer_uses_current_mechanic_and_unique_multiplier_evidence():
    sources = {
        "TowerReset": [dict(towerId="tower_001-test", layerNumber=1)],
        "IdolCard": [dict(id="active", characterId="test", examEffectType="ProduceExamEffectType_ExamReview")],
        "ProduceExamBattleConfig": [dict(id=f"p_exam_battle_config-tower_001-{i}", turn=8) for i in (1, 2)],
        "Character": [], "ProduceItem": [],
    }
    master = SimpleNamespace(rows=sources.__getitem__, npc_group=lambda _: [1],
                             gimmick_variants=lambda *_: ["a", "b"])
    tables = SimpleNamespace(master=lambda: master, layer_exam=lambda *_: None,
                             stage_items_for=lambda *_: [],
                             score_bonus_permils=lambda key, *_: [1, 2, int(key[-1])])
    catalog = StageCatalog(tables)
    reading = StageReading("active", 1, 8, (1, 2, 2), (1, 1, 1), "b", ())
    result = catalog.resolve(reading)
    assert result.config.endswith("-2")
    assert result.mechanic == "exam_review"
    assert result.gimmick == "b"
    with pytest.raises(ValueError, match="战斗配置"):
        catalog.resolve(StageReading("active", 1, 8, (1, 2, 2), None, "b", ()))
    with pytest.raises(ValueError, match="机关"):
        catalog.resolve(StageReading("active", 1, 8, (1, 2, 2), (1, 1, 1), None, ()))


def test_criteria_icons_are_not_part_of_the_parameter():
    rows = [dict(text=t, box=[480, y, 118, 36]) for t, y in zip(("O1929", "03388", "○3799"), (384, 442, 501))]
    assert read_parameters(rows) == (1929, 3388, 3799)
    assert read_parameters(rows[:2]) is None


def test_no_fixed_hand_guess_and_no_generated_card_as_natural_draw():
    a, b = Face("a", 1), Face("b", 0)
    engine = SimpleNamespace(order=(3, 2, 1), counts=(6, 5, 4), npc_draws=90, faces=(a, b), initial=(True, False))
    first = seedlock.Observation(1, "Vi", (a,))
    second = seedlock.Observation(2, "Da", (Face("created", 0),))
    assert seedlock.constraints(engine, [first, second]) == ["6,5,4", "0,1", "105", "0,1", "1,0", "0"]
    with pytest.raises(ValueError, match="固定起手"):
        seedlock.constraints(engine, [seedlock.Observation(1, "Vi", (b,))])
    with pytest.raises(ValueError, match="连续"):
        seedlock.constraints(engine, [second])


def test_multiple_seeds_and_cancellation_never_select_a_candidate():
    engine = Mock()
    engine.confirm_candidates.side_effect = lambda seeds, rows, check: [s for s in seeds if s != 1]
    survivors = seedlock.confirm(engine, [], 1, lambda: None, lambda _: None, [1, 3, 5])
    assert survivors == [3, 5]
    with pytest.raises(ValueError, match="全部"):
        seedlock.confirm(engine, [], 1, lambda: None, lambda _: None, [1])
    with pytest.raises(InterruptedError):
        seedlock.confirm(engine, [], 1, Mock(side_effect=InterruptedError), lambda _: None, [1, 3, 5])
    assert engine.confirm_candidates.call_count == 2
    engine.confirm_candidates.side_effect = None
    engine.confirm_candidates.return_value = [7]
    with pytest.raises(ValueError, match="异常种子"):
        seedlock.confirm(engine, [], 1, lambda: None, lambda _: None, [1, 3, 5])


def test_overlapped_plus_requires_a_unique_upgraded_form_in_the_deck():
    upgraded, plain = Face("one", 1), Face("one", 0)
    others = (Face("two", 0), Face("three", 0), Face("four", 1))
    hand = (plain, *others)
    assert seedlock.visible_grades((upgraded, *others), hand) == (upgraded, *others)
    assert seedlock.visible_grades((upgraded, plain, *others), hand) == hand
    assert seedlock.visible_grades((upgraded, *others), hand[:3]) == hand[:3]
    assert seedlock.visible_grades((upgraded, *others), (*others, plain)) == (*others, plain)


@pytest.mark.parametrize("name,value", [
    ("threads", "65"), ("profile", "0"), ("deck", "-1"), ("layer", "1000"), ("seconds", "0"),
    ("seconds", "100000"), ("deck", "not-a-number"),
])
def test_maa_checks_ranges_after_parsing_options(name, value):
    inputs = dict(threads=1, profile=1, deck=0, layer=2, seconds=3, relock=False, idol="")
    inputs[name] = value
    nodes = {
        "IdolRoadSearch": {"attach": {"objective": "score"}},
        "IdolRoadNavigate": {"custom_action_param": {"idol": inputs.pop("idol")}},
        "IdolRoadSearchSettings": {"enabled": inputs.pop("relock"), "attach": inputs},
    }
    with pytest.raises(ValueError):
        Options.from_maa(SimpleNamespace(get_node_data=nodes.get), SimpleNamespace(custom_action_param={"mode": "auto"}))


@pytest.mark.parametrize("phase", ["sample", "locked", "retry", "play", "settling"])
def test_reopen_only_discards_interrupted_unlocked_sample(store, document, tmp_path, phase):
    deck = store.save(document)
    store.lock(deck, "today", 123)
    state = dict(phase=phase, rows=[], pending={"sending": {"job": None}})
    store.checkpoint(deck, "today", state)
    with closing(Archive(root=tmp_path, clock=lambda: "today")) as opened:
        assert opened.seed(deck, "today") == 123
        if phase == "sample":
            assert opened.pending("today") is None and opened.checkpoint_info() is None
        else:
            assert opened.pending("today") == (deck, state)


def test_review_cannot_clear_a_newer_checkpoint(store, document, tmp_path):
    deck = store.save(document)
    store.checkpoint(deck, "today", dict(phase="play", in_flight=True))
    with closing(Archive(root=tmp_path, clock=lambda: "today")) as peer:
        stale = peer.checkpoint_info()
        current = dict(phase="play", in_flight=False, offset=1)
        store.checkpoint(deck, "today", current)
        with pytest.raises(ValueError, match="进度已变化"):
            peer.clear_reviewed(stale)
        assert peer.pending("today") == (deck, current)
        peer.clear_reviewed(peer.checkpoint_info())
    assert store.pending("today") is None
    assert store.db.execute("SELECT count(*) FROM results").fetchone()[0] == 0


@pytest.mark.parametrize("change", ["edit", "delete"])
def test_user_changes_clear_only_the_affected_checkpoint(store, document, change):
    deck = store.save(document)
    other = store.save(document, name="second", duplicate=True)
    store.lock(deck, "today", 10)
    store.lock(other, "today", 19)
    store.checkpoint(deck, "today", dict(phase="retry", seed=10))
    if change == "edit":
        updated = store.edit(deck.id, document=dict(document, max_stamina=75))
        assert store.seed(updated, "today") is None
    else:
        store.delete(deck.id)
    assert store.pending("today") is None
    assert store.seed(other, "today") == 19


@pytest.mark.parametrize("next_day", ["today", "tomorrow"])
def test_stale_version_or_day_is_not_resumed(store, document, tmp_path, next_day):
    deck = store.save(document)
    store.lock(deck, "today", 10)
    store.checkpoint(deck, "today", dict(phase="retry", seed=10))
    if next_day == "today":
        store.db.execute("UPDATE checkpoint SET version='previous'")
        store.db.execute("UPDATE seeds SET version='previous'")
    with closing(Archive(root=tmp_path, clock=lambda: next_day)) as opened:
        assert opened.pending(next_day) is None and opened.seed(deck, next_day) is None
        opened.checkpoint(deck, next_day, {"phase": "sample"})
        assert opened.pending(next_day) == (deck, {"phase": "sample"})


@pytest.mark.parametrize("relock", [False, True])
def test_empty_profile_auto_reads_once_then_starts_first_sample(monkeypatch, store, document, relock):
    from agent.idol_road_search import live

    store.clock = tower_game_day
    assert store.list_decks() == []
    battle = Mock()
    engine = SimpleNamespace(faces=("a", "b"))
    reader, prepare, scanner = Mock(return_value=document), Mock(), Mock()
    monkeypatch.setattr(workflow, "Archive", lambda _: store)
    monkeypatch.setattr(workflow, "navigate", Mock(return_value="formation"))
    monkeypatch.setattr(workflow, "read_formation", reader)
    monkeypatch.setattr(workflow, "TowerEngine", Mock(return_value=engine))
    monkeypatch.setattr(workflow, "prepare_battle", prepare)
    monkeypatch.setattr(workflow, "scanner_path", scanner)
    monkeypatch.setattr(live, "Playback", Mock())
    monkeypatch.setattr(live, "hiro_maa_vision", lambda _: nullcontext())
    start = Mock(side_effect=InterruptedError("at challenge"))
    monkeypatch.setattr(live.Session, "_challenge", start)
    with pytest.raises(InterruptedError, match="at challenge"):
        workflow.run_task(Options("auto", relock=relock), lambda: battle, lambda: False, Mock())
    scanner.assert_called_once()
    reader.assert_called_once()
    prepare.assert_called_once_with(battle, engine)
    start.assert_called_once()
    battle.click.assert_not_called()


def test_choice_page_without_a_matching_action_cannot_resume(monkeypatch, store):
    store.clock = tower_game_day
    monkeypatch.setattr(workflow, "Archive", lambda _: store)
    monkeypatch.setattr(workflow, "navigate", Mock(return_value="choice"))
    battle = Mock()
    with pytest.raises(ValueError, match="选择弹窗"):
        workflow.run_task(Options("auto"), lambda: battle, lambda: False, Mock())
    battle.click.assert_not_called()


@pytest.mark.parametrize("stopped", [True, False])
def test_maa_offline_entry_never_opens_an_input_endpoint(monkeypatch, store, document, stopped):
    from produce_action_stub import load_produce_module

    produce = load_produce_module()
    nodes = json.loads(Path("assets/resource/base/pipeline/IdolRoad.json").read_text("utf-8"))
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=stopped), get_node_data=nodes.get)
    params = SimpleNamespace(custom_action_param=nodes["IdolRoadSearch"]["custom_action_param"])
    store.clock = tower_game_day
    deck = store.save(document)
    store.lock(deck, store.clock(), 3)
    monkeypatch.setattr(workflow, "Archive", lambda _: store)
    monkeypatch.setattr(workflow, "TowerEngine", Mock())
    plan = Mock(return_value=route())
    monkeypatch.setattr(workflow, "_plan", plan)
    endpoint = Mock(side_effect=AssertionError("No input or capture required"))
    monkeypatch.setattr(produce, "_open_idol_road_maa", endpoint)
    assert produce.IdolRoadSearch().run(context, params) is not stopped
    assert plan.call_count == int(not stopped)
    endpoint.assert_not_called()


def test_formation_entry_refuses_unverified_endpoint(monkeypatch, store):
    from produce_action_stub import load_produce_module

    produce = load_produce_module()
    nodes = json.loads(Path("assets/resource/base/pipeline/IdolRoad.json").read_text("utf-8"))
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False), get_node_data=nodes.get)
    params = SimpleNamespace(custom_action_param=nodes["IdolRoadScanFormation"]["custom_action_param"])
    store.clock = tower_game_day
    monkeypatch.setattr(workflow, "Archive", lambda _: store)
    monkeypatch.setattr(workflow, "navigate", Mock(side_effect=AssertionError("No navigation without endpoint proof")))
    endpoint = Mock(side_effect=ValueError("input ownership is not active"))
    monkeypatch.setattr(produce, "_open_idol_road_maa", endpoint)
    assert produce.IdolRoadSearch().run(context, params) is False
    endpoint.assert_called_once_with(context, produce._report_idol_road)
