"""No GUI or campaign launch. All evidence belongs to the first actual frame."""

import sys
import json
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from agent.exam_tracker import hif
from agent.exam_tracker.evidence import face_key, public_card


def _event(kind, **args):
    return NS(kind=kind, args=args, origin="review" if kind == "DECK_REVIEW" else "action", confirmed=True)


@pytest.fixture
def opening(monkeypatch):
    monkeypatch.setitem(sys.modules, "gakumas_exam.grow", NS(GT={"InitialAdd": 39}))
    # The branch's ID itself says nothing about InitialAdd. Only the grow
    # effect at its *current* level determines the result.
    class Master:
        def get(self, table, key, variant=None):
            if table == "ProduceCard":
                return {"isInitial": key == "z" and variant == 0}
            if table == "ProduceCardGrowEffect":
                return {"effectType": 39 if key == "a2" else 4}
            if table == "ProduceItem":
                return {"produceItemEffectIds": ["charge"]}
            if table == "ProduceItemEffect":
                return {"effectCount": 3, "produceExamStatusEnchantId": "enchant-p_item_effect_1"}
            if table == "ProduceCustomizeItem":
                return {"produceEffectIds": ["other", "before"]}
            if table == "ProduceEffect":
                return {"produceEffectType": 127 if key == "before" else 44, "produceExamStatusEnchantId": "outer"}

        @property
        def catalog(self):
            return self

        def by_id(self, table, key):
            assert table == "ProduceCardCustomize"
            return [dict(customizeCount=n, produceCardGrowEffectIds=[key + str(n)]) for n in (1, 2)]

    rows = [
        dict(card_id="z", upgrade=0, customized=False, n=34),
        dict(card_id="same", upgrade=1, customized=True, customize={"b": 1}, n=20),
        dict(card_id="same", upgrade=1, customized=True, customize={"a": 2}, n=11),
        dict(card_id="other", upgrade=0, customized=False, n=1),
    ]
    params = dict(Vo=900, Da=1200, Vi=650)
    produce = dict(mode="produce-008", deck=rows, deck_size=4, params=params, items=["pitem-1"],
                   supports=[dict(id=f"s{i}", level=40, permil=i + 50) for i in range(6)])
    produce.update(seed=123, randomState=765, hidden=["never disclose"])
    ledger = [_event("DECK_REVIEW", deck=deepcopy(rows), deck_size=4, source="menu_review"),
              _event("DECK_REVIEW", deck=deepcopy(rows), deck_size=4, source="exam_zones")]
    state = NS(produce=produce, pending_review=[], ledger=ledger,
               field_status={"produce.deck": "verified"}, sources={"produce.params": NS(origin="screen")})
    entry = NS(produce="produce-008", idol="i_card-kcna-3-014", round_key="final", max_stamina=34, parameters=tuple(params.values()))
    host = NS(session=NS(state=state, trace=object()), label="r2", entry=entry,
              opening_panel={"permil": dict(Vo=800, Da=1800, Vi=1100)})
    rules = NS(master=Master(), items=[("item", "pitem-1")], drink_forms={"d": "bottle"},
               start_enchants=("outer2",), chinai77_deck=deepcopy(rows))
    native = NS(rules=rules, native=NS(exam_card_play_count=0), multipliers=(800, 1800, 1100))
    # Host formation handles, panel order and production index all differ.
    a, b, z, other = (NS(instance_id=f"formation:{n}") for n in range(4))
    deck = NS(all_cards=[a, b, z, other], hand=[a, z], draw_pile=[b, other])
    request = NS(state=NS(turn=1, deck=deck, stamina=22, max_stamina=34), drink_slots=[(0, "d"), (2, "d")])
    exam = dict(produce=entry.produce, idol=entry.idol, step="AUDITION_FINAL", turn=1,
                permil=list(native.multipliers), types=[1, 2, 1])
    view = dict(exam=exam, num=dict(stamina=22, max_stamina=34, plays=0), drinks=["bottle", "bottle"], played=[],
                hand=[dict(id="same", u=2, c=[["a", 2]], p=1), dict(id="z", u=1, p=0)],
                deck=[dict(id="same", u=1, c=[["b", 1]]), dict(id="other", u=0)], grave=[], lost=[], hold=[])
    pairs = sorted(zip(view["deck"], deck.draw_pile, strict=True), key=lambda pair: face_key(public_card(pair[0])))
    proof = dict(zones=dict(hand=[a.instance_id, z.instance_id], deck=[c.instance_id for _, c in pairs]),
                 modifiers={a.instance_id: dict(tmp=0, supports=["s2"]), z.instance_id: dict(tmp=1, supports=[])})
    return NS(host=host, native=native, request=request, view=view, proof=proof, rows=rows, state=state)


def _capture(data):
    return hif.capture(data.host, data.native, data.request, data.view, data.host.label, proof=data.proof)


@pytest.mark.parametrize(("stage", "mode", "round_key"), [
    ("qualify-1", "produce-007", "mid1"), ("qualify-2", "produce-007", "mid2"), ("qualify-3", "produce-007", "final"),
    ("r1", "produce-008", "mid1"), ("r2", "produce-008", "final"),
])
def test_original_list_order_not_zones_or_numbers(opening, stage, mode, round_key):
    x = opening
    x.host.label = stage
    x.host.entry.produce = x.state.produce["mode"] = x.view["exam"]["produce"] = mode
    x.host.entry.round_key = round_key
    x.view["exam"]["step"] = "AUDITION_" + round_key.upper()
    before = deepcopy((x.rows, x.proof, x.view, x.state.ledger))
    result = _capture(x)
    assert result["order_verified"] and result["resources_verified"] and result["missing"] == []
    assert result["order_source"] == "menu_review"
    assert result["instances"] == ["formation:2", "formation:1", "formation:0", "formation:3"]
    assert result["placed"] == [True, False, True, False]
    doc = result["loadout"]
    assert (doc["schema"], doc["produce_id"], doc["round"]) == ("gkms.hif_loadout.v1", mode, round_key)
    assert [(c["produce_card_id"], c["current_upgrade_count"]) for c in doc["deck_cards"]] == [
        ("z", 0), ("same", 1), ("same", 1), ("other", 0)]
    assert doc["deck_cards"][2]["customizes"] == [{"id": "a", "customize_count": 2}]
    assert doc["parameters"] == {"1": 900, "2": 1200, "3": 650}
    assert doc["score_bonus_permils"] == {"1": 800, "2": 1800, "3": 1100}
    assert (doc["starting_stamina"], doc["max_stamina"]) == (22, 34)
    assert doc["produce_item_ids"] == ["pitem-1"] and doc["drink_ids"] == ["bottle"] * 2
    assert doc["lesson_start_enchant_ids"] == ["outer2"] and doc["memory_ability_ids"] == []
    assert doc["support_cards"][-1] == {"support_card_id": "s5", "permil": 55}
    assert not {"seed", "randomState", "types", "turn_parameter_types", "hidden", "rng", "burn"}.intersection(doc)
    assert json.loads(json.dumps(result)) == result
    x.view["deck"].reverse()
    x.request.state.deck.draw_pile.reverse()
    assert result == _capture(x)
    x.view["deck"].reverse()
    doc["deck_cards"][2]["customizes"].clear()
    assert before == (x.rows, x.proof, x.view, x.state.ledger)


@pytest.mark.parametrize("issue", ["zones_only", "guessed", "pending", "gap", "reordered", "auto_process"])
def test_zone_review_cannot_establish_or_repair_order(opening, issue):
    ledger = opening.state.ledger
    if issue == "zones_only":
        ledger.pop(0)
    elif issue == "guessed":
        ledger[0].args["guessed"] = [1]
    elif issue == "pending":
        opening.state.pending_review.append("produce.deck")
    elif issue == "gap":
        ledger.insert(1, _event("UNMODELED_CHANGE", field="produce.deck"))
    elif issue == "auto_process":
        ledger.insert(1, _event("CARD_AUTO_PROCESS"))
    else:
        ledger[0].args["deck"].reverse()
    got = _capture(opening)
    assert not got["order_verified"] and got["order_source"] == "produce.deck"
    assert "original_order" in got["missing"]


def test_acquisition_and_indexed_customization_after_real_review(opening):
    review = opening.state.ledger[0]
    review.args["deck"].pop()
    review.args["deck_size"] = 3
    review.args.pop("source")
    review.args["deck"][1] = dict(card_id="same", upgrade=1, customized=False)
    opening.state.ledger[1:1] = [
        _event("CARD_CUSTOMIZE", card_id="same", deck_index=1, customize_id="b", levels=1),
        _event("SHOP_BUY", source="interval", card_id="other", upgrade=0),
    ]
    result = _capture(opening)
    assert result["order_verified"] and result["order_source"] == "deck_list"
    opening.state.ledger[2].origin = "inferred"
    assert not _capture(opening)["order_verified"]
    opening.state.ledger[2].origin = "action"
    opening.state.ledger[1].args.pop("deck_index")
    assert not _capture(opening)["order_verified"]


def test_badges_do_not_distinguish_different_branches_of_the_same_card(opening):
    for row in opening.state.ledger[0].args["deck"]:
        row.pop("customize", None)
    got = _capture(opening)
    assert not got["order_verified"] and "original_order" in got["missing"]


def test_badge_for_a_unique_memory_branch_can_be_completed_by_confirmed_deck(opening):
    # The second copy is explicitly ordinary. Only one customized copy is
    # consistent with both the receipt ledger and the opening observation.
    for rows in (opening.rows, opening.native.rules.chinai77_deck, opening.state.ledger[0].args["deck"]):
        rows[1].pop("customize")
        rows[1]["customized"] = False
    opening.rows[2].pop("customize")
    opening.state.ledger[0].args["deck"][2].pop("customize")
    opening.view["deck"][0].pop("c")
    opening.proof["zones"]["deck"] = ["formation:3", "formation:1"]
    got = _capture(opening)
    assert got["order_verified"] and got["placed"] == [True, False, True, False]


def test_equivalent_handles_after_sorted_rebuild_are_not_proof_of_physical_identity(opening):
    x = opening
    for rows in (x.rows, x.native.rules.chinai77_deck, x.state.ledger[0].args["deck"]):
        rows[1]["customize"] = {"a": 2}
    x.view["deck"][0]["c"] = [["a", 2]]
    got = _capture(x)
    assert set(got["instances"]) == {c.instance_id for c in x.request.state.deck.all_cards}
    assert not got["order_verified"] and "instance_mapping" in got["missing"]


def test_current_support_rates_are_read_only_and_bound_to_this_trace(opening, monkeypatch):
    from agent.route import chinai77

    x = opening
    team = [dict(id=f"s{i}", level=40) for i in range(6)]
    tracker = NS(_facts={"supports": team}, _support_cache={(f"s{i}", 40): (50 + i, {}) for i in range(6)})
    before = deepcopy(tracker)
    campaign = NS(trace=x.host.session.trace, tracker=tracker)
    monkeypatch.setattr(chinai77, "current_campaign", lambda: campaign)
    x.state.produce["supports"] = [{"support_card_id": "s0", "level_now": 40}]
    assert _capture(x)["resources_verified"] and before == tracker
    x.state.produce["supports"][0]["level_now"] = 35
    with pytest.raises(ValueError, match="support_conflict"):
        _capture(x)
    campaign.trace = object()
    assert not _capture(x)["resources_verified"]


def test_no_undeclared_item_or_unverified_counter_is_promoted(opening):
    opening.view["ench"] = [["enchant-p_item_effect_1", 3, -1], ["enchant-p_item_effect_extra", 1, -1]]
    opening.host.item_uses = {"item": 1}
    got = _capture(opening)
    assert not got["resources_verified"] and {"item_charges", "item_enchants"} <= set(got["missing"])
    assert got["loadout"]["produce_item_ids"] == ["pitem-1"]


def test_nonpublic_source_does_not_supply_loadout(opening):
    opening.state.sources["produce.deck"] = NS(origin="save")
    with pytest.raises(ValueError, match="nonpublic"):
        _capture(opening)


def test_only_wire_identifiers_may_leave_the_host(opening):
    opening.native.rules.start_enchants = ({"id": "outer", "seed": 123},)
    with pytest.raises(ValueError, match="unknown_resource"):
        _capture(opening)


def test_missing_resources_do_not_become_empty_verified_team_or_guessed_placement(opening):
    x = opening
    x.native.rules.start_enchants = None
    x.native.rules.master.get = lambda *args: None
    x.state.produce["supports"].pop()
    x.state.produce.pop("items")
    x.host.opening_panel = {}
    got = _capture(x)
    assert got["order_verified"] and not got["resources_verified"]
    assert got["placed"] == [None] * 4
    assert {"memory_enchants", "support_cards", "score_bonus_permils", "item_inventory", "placed"} <= set(got["missing"])


def test_permanent_custom_item_is_separate_from_memory_and_needs_reaction_count(opening):
    opening.state.produce["items"].append("customize_pitem-123")
    got = _capture(opening)
    assert got["loadout"]["main_item_enchant_ids"] == ["outer"]
    assert got["loadout"]["lesson_start_enchant_ids"] == ["outer2"]
    assert got["missing"] == ["custom_item_reactions"] and not got["resources_verified"]


def test_no_entry_parameters_requires_measured_bonus_and_production_values(opening):
    opening.host.entry.parameters = None
    assert _capture(opening)["loadout"]["parameters"]["2"] == 1200
    opening.host.opening_panel = {}
    with pytest.raises(ValueError, match="unbound_parameters"):
        _capture(opening)


@pytest.mark.parametrize("issue", ["play", "stage", "resume", "branch", "missing_badge", "duplicate", "slot", "grade", "stamina"])
def test_conflicting_opening_does_not_get_a_loadout(opening, issue):
    x = opening
    if issue == "play":
        x.native.native.exam_card_play_count = 1
    elif issue == "stage":
        x.view["exam"]["step"] = "AUDITION_MID2"
    elif issue == "resume":
        x.host.recovered_position = {}
    elif issue == "branch":
        x.view["hand"][0]["c"] = [["b", 1]]
    elif issue == "missing_badge":
        x.native.rules.chinai77_deck[2].pop("customize")
    elif issue == "duplicate":
        x.proof["zones"]["deck"][0] = "formation:2"
    elif issue == "slot":
        x.request.drink_slots.pop()
    elif issue == "grade":
        x.proof["modifiers"].clear()
    else:
        x.view["num"]["stamina"] = 34
    with pytest.raises(ValueError):
        _capture(x)
