"""Shadow Tower evidence uses only the formation and already available rules."""

import sys
import json
import subprocess
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from agent.exam_tracker import tower, worker
from agent.exam_tracker.evidence import Exam, Replay


def _opening(*, engine=True):
    fixed = "pitem_tower_001-exam_review-1-stage_017"
    gimmick = "p_exam_gimmick-tower_001-exam_review-0001-stage_017"
    exam = dict(
        produce_exam_battle_config_id="config17",
        produce_exam_gimmick_effect_group_id=gimmick,
        produce_exam_battle_npc_group_id="npc17",
        exam_effect_type=31,
        produce_item_ids=[fixed],
    )
    binding = dict(tower_id="tower_001-hski", layer=17, mechanic="exam_review", exam=exam, turns=12)
    overview = NS(layer=17, turns=12, multiplier_permils=(3000, 4000, 5000), max_stamina=41)
    idol = NS(idol_card_id="i_card-hski-3-015", initial_cards=(("basic", 0),))
    ids = ("same", "other", "same", "base")
    cards = tuple(NS(card_id=cid, upgraded=cid == "same") for cid in ids[:-1])
    loadout = NS(overview=overview, idol=idol, cards=cards)
    rows = [
        dict(id="z", upgrade_count=1, customizes=[dict(id="second", customize_count=2)]),
        dict(id="a", upgrade_count=0),
        dict(id="z", upgrade_count=1, customizes=[dict(id="first", customize_count=1)]),
        dict(id="basic", upgrade_count=0),
    ]
    if engine:
        loadout.document = dict(
            schema="gkms.exam_loadout.v1",
            produce_id="tower",
            round="final",
            layer=17,
            tower_id=binding["tower_id"],
            mechanic=binding["mechanic"],
            exam=deepcopy(exam),
            idol_card_id=idol.idol_card_id,
            max_stamina=41,
            starting_stamina=41,
            score_bonus_permils={"1": 3000, "2": 4000, "3": 5000},
            produce_cards=rows,
            produce_item_ids=["memory", fixed],
            drink_ids=[],
        )
    items = [("1", "memory"), ("2", fixed)]
    rules = NS(
        stage=NS(identity=gimmick, fixed_items=({"id": fixed},)),
        cards={("a", 0): ["other"], ("z", 1): ["same"], ("basic", 0): ["base"]},
        items=items if engine else items[::-1],
    )
    host = NS(loadout=loadout, native_rules=rules, rust_stage=binding, deck_ids=ids, unread_formation_cards=0)
    # No simulated deck, device, recognizer, callback or policy is present.
    session = NS(rules=rules, unread_formation_cards=0)
    refs = [NS(instance_id=f"formation:{i}", card_id=cid) for i, cid in enumerate(ids)]
    request = NS(state=NS(turn=1, deck=NS(all_cards=refs[::-1])))
    observation = dict(
        exam=dict(produce="tower", idol=idol.idol_card_id, turn=1, limit=12, permil=list(overview.multiplier_permils), types=[2, 1, 3]),
        num=dict(stamina=39, max_stamina=41, plays=0),
        drinks=[],
        hand=[dict(id="a", u=0)],
        deck=[dict(id="basic", u=0), dict(id="z", u=1), dict(id="z", u=1)],
    )
    return host, session, request, observation, "label-without-floor"


def test_engine_capture_preserves_physical_order_basic_suffix_and_per_instance_customizations(monkeypatch):
    args = _opening()
    host = args[0]
    monkeypatch.setitem(sys.modules, "agent.idol_road_search.setup", None)
    result = tower.capture(*args)
    doc = result["document"]
    assert result["order_verified"] and result["resources_verified"] and not result["missing"]
    assert result["instances"] == [f"formation:{i}" for i in range(4)]
    assert doc == host.loadout.document
    assert doc["starting_stamina"] == 41
    host.loadout.document["produce_cards"][0]["customizes"].clear()
    host.rust_stage["exam"]["produce_item_ids"].clear()
    assert doc["produce_cards"][0]["customizes"] == [{"id": "second", "customize_count": 2}]
    assert doc["exam"]["produce_item_ids"]


def test_missing_optional_product_path_keeps_a_public_replay(monkeypatch):
    args = _opening()
    view = args[3]
    view["exam"].update(plan=2, step=None)
    view.update(grave=[], lost=[], hold=[], legal=[["end"]])
    monkeypatch.setitem(sys.modules, "agent.idol_road_search.setup", None)
    loadout = tower.prepare(tower.capture(*args)["document"])
    replay = Replay(Exam("run", "17", "attempt", "tower"), view)
    request = replay.request(measured=[2], ordered_loadout=loadout)
    assert request["mode"] == "observe" and request["loadout"] == {}
    assert request["initial"]["hand"] == view["hand"]
    assert request["initial"]["exam"]["types"] == [2] + [None] * 11


def test_prepare_reuses_checked_setup_and_preserves_branches(monkeypatch):
    doc = tower.capture(*_opening())["document"]
    setup = {
        "opening": {
            "deck": [
                dict(id="z", upgradeCount=1, customizeCount=2),
                dict(id="a", upgradeCount=0, customizeCount=0),
                dict(id="z", upgradeCount=1, customizeCount=1),
                dict(id="basic", upgradeCount=0, customizeCount=0),
            ]
        }
    }

    def checked_setup(source):
        assert source is doc
        return object(), setup, ()

    monkeypatch.setitem(sys.modules, "agent.idol_road_search.setup", NS(checked_setup=checked_setup))
    prepared = tower.prepare(doc)
    assert [card["_benchCustomizes"] for card in prepared["opening"]["deck"]] == [[["second", 2]], [], [["first", 1]], []]
    assert "_benchCustomizes" not in setup["opening"]["deck"][0]
    setup["opening"]["deck"].reverse()
    with pytest.raises(ValueError, match="order changed"):
        tower.prepare(doc)


@pytest.mark.parametrize("reject", [True, False])
def test_worker_prepares_only_the_document_in_a_separate_interpreter_once_per_attempt(monkeypatch, tmp_path, reject):
    args = _opening()
    view = args[3]
    view["exam"].update(plan=2, step=None)
    view.update(grave=[], lost=[], hold=[], legal=[["end"]])
    opening = tower.capture(*args)
    exam = Exam("run", "17", "attempt", "tower")
    prefix = worker.Prefix(exam, Replay(exam, view), opening, (2,), (), (), {}, None, None)
    setup = dict(opening={"deck": []}, order=[2, 1, 3], counts=[3, 3, 3])
    calls = []

    def prepare_once(cmd, **kwargs):
        assert cmd[0] == sys.executable and cmd[-1].endswith("tower.py")
        assert "-I" in cmd and "-B" in cmd
        assert json.loads(kwargs["input"]) == opening["document"]
        calls.append(cmd)
        if reject:
            raise subprocess.CalledProcessError(1, cmd)
        return NS(stdout=json.dumps(setup).encode())

    def inspect(binary, master, request, **kwargs):
        assert request["mode"] == ("observe" if reject else "verify")
        assert request["loadout"] == ({} if reject else setup)
        return {"status": "public" if reject else "ambiguous"}

    asset = tmp_path / "asset"
    asset.touch()
    monkeypatch.setattr(worker, "_assets", lambda _: (asset, asset))
    monkeypatch.setattr(tower, "prepare", lambda _: pytest.fail("must not use the host SQLite connection"))
    monkeypatch.setattr(tower.subprocess, "run", prepare_once)
    monkeypatch.setattr(worker, "track", inspect)
    survey = worker.Worker()
    for _ in range(2):
        result = survey.evaluate(prefix)
        assert result.get("verification_issue") == ("tower_setup_unavailable" if reject else None)
    assert len(calls) == 1


@pytest.mark.parametrize("uinet", [False, True])
def test_ordinary_formation_keeps_actual_layer_and_explicitly_unknown_customizations(uinet):
    args = _opening(engine=False)
    host, session, _, observation, _ = args
    if uinet:
        session.rules.formation_stage, host.rust_stage = host.rust_stage, None
    result = tower.capture(*args)
    doc = result["document"]
    assert result["order_verified"] and not result["resources_verified"]
    assert "customizations" in result["missing"]
    assert [(card["id"], card["upgrade_count"]) for card in doc["produce_cards"]] == [("z", 1), ("a", 0), ("z", 1), ("basic", 0)]
    assert all("customizes" not in card for card in doc["produce_cards"])
    assert doc["produce_item_ids"] == ["memory", *doc["exam"]["produce_item_ids"]]
    assert doc["layer"] == 17 and doc["starting_stamina"] == 41
    assert doc["score_bonus_permils"] == {"1": 3000, "2": 4000, "3": 5000}
    observation["exam"]["types"].reverse()
    observation["deck"].reverse()
    assert tower.capture(*args) == result


def test_unbound_floor_does_not_query_master_or_borrow_another_attempt():
    args = _opening(engine=False)
    args[0].rust_stage = None
    with pytest.raises(ValueError, match="tower_stage_unbound"):
        tower.capture(*args)


def test_learnt_card_appended_after_basic_cannot_repair_the_original_slot():
    args = _opening(engine=False)
    host, session, *_ = args
    host.loadout.cards[1].card_id = None
    host.deck_ids = ("same", "same", "base")
    assert session.unread_formation_cards == 0
    with pytest.raises(ValueError, match="incomplete_formation"):
        tower.capture(*args)


@pytest.mark.parametrize(
    ("break_evidence", "reason"),
    [
        (lambda h, s, r, v: h.rust_stage.update(layer=18), "stage_mismatch"),
        (lambda h, s, r, v: h.rust_stage.update(turns=13), "stage_mismatch"),
        (lambda h, s, r, v: setattr(s.rules.stage, "identity", "other"), "stage_mismatch"),
        (lambda h, s, r, v: s.rules.items.pop(), "fixed_items_mismatch"),
        (lambda h, s, r, v: h.loadout.document.update(layer=16), "engine_document_mismatch"),
        (lambda h, s, r, v: h.loadout.document["produce_cards"].reverse(), "engine_document_mismatch"),
        (lambda h, s, r, v: v["exam"].update(permil=[100, 200, 300]), "opening_mismatch"),
        (lambda h, s, r, v: v["num"].update(plays=1), "opening_mismatch"),
        (lambda h, s, r, v: setattr(r.state.deck.all_cards[0], "instance_id", "formation:1"), "instance_mismatch"),
        (lambda h, s, r, v: s.rules.cards.update({("b", 0): ["other"]}), "ambiguous_form"),
        (lambda h, s, r, v: setattr(h.loadout.idol, "initial_cards", (("z", 1),)), "formation_grade_mismatch"),
    ],
)
def test_conflicting_opening_is_not_forwarded(break_evidence, reason):
    args = _opening()
    break_evidence(*args[:4])
    with pytest.raises(ValueError, match=reason):
        tower.capture(*args)
