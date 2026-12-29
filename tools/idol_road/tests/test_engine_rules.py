"""Real local worker, synthetic decks only. No input, sampling session or daily archive."""

from types import SimpleNamespace
from functools import lru_cache

import pytest

from agent.idol_road_search import worker
from agent.idol_road_search.setup import _card
from agent.idol_road_search.engine import TowerEngine
from tools.idol_road.tests.test_stages import synthetic_formations

SEED = 8765432
BASIC = "p_card-00-men-0_003"
SLEEPY = "exam_card_play_aggressive-0001-stage_023"
DEBUFF = "exam_lesson_buff-0001-stage_026"
LOST = "exam_review-0001-stage_027"
FIREWORK = "p_card-02-ido-3_073"


@lru_cache(maxsize=1)
def floors():
    return {row["exam"]["produce_exam_gimmick_effect_group_id"].split("tower_001-")[1]: row
            for row in synthetic_formations()}


def setup_for(floor, card=BASIC, grade=0, *, copies=16, custom=None):
    """Isolate a rule with a repeatable hand, keeping the bound floor and fixed items."""
    setup = TowerEngine(floors()[floor]).setup
    config = setup["opening"]
    deck = [dict(id=card, upgrade_count=grade, customizes=custom or [])] * copies
    deck += [dict(id=BASIC, upgrade_count=0)] * (16 - copies)
    config["deck"] = [_card(i, row)[0] for i, row in enumerate(deck)]
    return setup


def replay(setup, *actions):
    return worker.request("replay", setup, SEED, moves=[dict(action=i) for i in actions])


@pytest.mark.parametrize(("seed", "sleep_slot"), [(SEED, 1), (1, 0)])
def test_tower_random_insert_can_land_on_either_side_of_last_card(seed, sleep_slot):
    # Deal two, then 冒険心+ draws one before inserting 眠気 into the one-card deck.
    setup = setup_for(DEBUFF, "p_card-02-men-2_101", 1)
    setup["opening"]["deck"] = setup["opening"]["deck"][:4]
    moves = [dict(action=0), dict(action=-1)]
    first, after, second = worker.request("replay", setup, seed, moves=moves)["frames"]
    assert len(first["hand"]) == len(after["hand"]) == 2
    assert second["hand"][sleep_slot][1] == "p_card-00-acc-0_002"
    assert second["hand"][1 - sleep_slot][1] == "p_card-02-men-2_101"


def test_opening_deal_applies_turn_start_once_and_keeps_all_initials():
    setup = setup_for("exam_parameter_buff-0002-stage_009")
    assert len(replay(setup)["frames"][0]["hand"]) == 4
    setup = setup_for("exam_full_power-0001-stage_018", "p_card-03-men-2_066", 1, copies=4)
    first, second = replay(setup, -1)["frames"]
    assert len({card[0] for card in first["hand"]}) == 4
    assert {card[1] for card in first["hand"]} == {"p_card-03-men-2_066"}
    assert len(second["hand"]) == 3


def test_draw_penalties_and_rounding_do_not_stack_on_first_turn():
    first, second = replay(setup_for(DEBUFF), 0)["frames"]
    assert len(first["hand"]) == 2
    assert second["block"] == 2  # 4 minus ceil(4 * 333/1000)
    assert second["stamina"] == first["stamina"] - 2
    first, second, third = replay(setup_for(SLEEPY), 0, -1)["frames"]
    assert len(first["hand"]) == 2
    assert second["block"] == 0
    assert second["stamina"] == third["stamina"] == first["stamina"] - 2


def test_floor_stamina_modifier_does_not_charge_a_status_card():
    branch = dict(id="p_card_custom-040-g_effect-cost_parameter_buff_reduce-1", customize_count=1)
    first, second = replay(setup_for(DEBUFF, "p_card-01-men-2_041", 1, custom=[branch]), 0)["frames"]
    assert first["stamina"] == second["stamina"]
    assert second["block"] == 3


@pytest.mark.parametrize(("grade", "score", "stamina"), [(1, 156, 50), (2, 125, 54)])
def test_fixed_stamina_filter_at_four_and_below(grade, score, stamina):
    setup = setup_for("exam_card_play_aggressive-0001-stage_021", FIREWORK, grade, copies=1)
    opening = setup["opening"]
    opening["attributePermils"] = dict.fromkeys(("vocal", "dance", "visual"), 31120)
    opening["maxStamina"] = opening["stamina"] = 54
    first, second = replay(setup, 0)["frames"]
    assert first["hand"][0][1:3] == [FIREWORK, grade]
    assert (second["score"], second["stamina"]) == (score, stamina)


def test_required_turns_are_completed_turns():
    setup = setup_for(LOST, "p_card-02-sup-3_182", 1)
    with pytest.raises(ValueError, match="动作不可用"):
        replay(setup, -1, 0)
    frames = replay(setup, -1, -1, 0)["frames"]
    assert frames[2]["turn"] == 3 and len(frames) == 4


def test_panic_belongs_to_each_dealt_card_and_replays_exactly():
    setup = setup_for("exam_full_power-0001-stage_016")
    first, second = replay(setup, -1)["frames"]
    assert all(row[-1] == 0 for row in first["hand"])
    assert all(1 <= row[-1] <= 15 for row in second["hand"])
    assert second == replay(setup, -1)["frames"][-1]


@pytest.mark.parametrize(("floor", "cid", "key", "limit", "fail"), [
    (DEBUFF, "p_card-00-act-0_001", "debuffs_min", 3, 4),
    (LOST, FIREWORK, "lost_ssr_max", 1, 0),
])
def test_star_objectives_count_debuffs_and_only_lost_ssr(floor, cid, key, limit, fail):
    setup = setup_for(floor, cid, int(cid == FIREWORK))
    setup["objective"].update(rivals=[0], **{key: limit})
    assert replay(setup, 0)["stars"] == 3
    setup["objective"][key] = fail
    assert replay(setup, 0)["stars"] == 2


def test_random_card_is_added_as_a_new_instance():
    first, second = replay(setup_for(DEBUFF, "p_card-00-sup-3_024", 1), 0)["frames"]
    assert len(second["hand"]) == len(first["hand"]) == 2
    assert second["hand"][0] == first["hand"][1]
    assert second["hand"][1][0] not in {row[0] for row in first["hand"]}
    assert second["hand"][1][2] == 1


def test_public_worker_consults_real_board_without_advancing_the_host(monkeypatch):
    from dataclasses import replace

    from native_floor import make_floor

    from agent.live_decision.high_score.contracts import PlanType
    from agent.live_decision.high_score.decision_box import open_native_decision_box

    assert list(worker.events({"command": "capabilities"}, timeout=10)) == [{"public": True}]
    session, box, hud = make_floor(1, None, layer=27, drinks=((0, "14"), (2, "14"), (3, "22")))
    from agent.production.bench_bridge.tower import layer_exam

    stage = layer_exam("tower_001-jsna", 27, "exam_review")
    form = SimpleNamespace(idol=SimpleNamespace(plan=PlanType.LOGIC, idol_card_id="i_card-jsna-3-017"),
                           overview=SimpleNamespace(layer=27, turns=18, multiplier_permils=session.multipliers))
    opening = box.request
    box, session = open_native_decision_box(
        "gakumas-engine", session.rules, opening, form, [1], item_uses=dict.fromkeys(opening.state.items),
        statuses={}, rust_stage=stage)
    legal = session.legal_actions(opening, replace(hud, available_drinks=(2, 3)))
    before = session.native.export_json()
    events = worker.events
    requests = []

    def capture(payload, **kwargs):
        requests.append(payload)
        return events(payload, **kwargs)

    monkeypatch.setattr(worker, "events", capture)
    picked = box.choose(box.request, legal)
    assert picked == box.pending_action and picked in legal
    assert session.native.export_json() == before
    request, = requests
    snap = request["snapshot"]
    assert request["command"] == "public" and snap["playedGuids"] == []
    assert request["legal"] == [0, 1, 2, -3, -4, -1]
    bad_requests = [
        dict(request, seed=SEED),
        dict(request, snapshot=dict(snap, randomState=SEED)),
        dict(request, snapshot=dict(snap, turnTargets=["vocal", "dance"])),
        dict(request, snapshot=dict(snap, playedGuids=["other-exam"])),
        dict(request, snapshot=dict(snap, deck=[*snap["deck"], snap["hand"][0]])),
        dict(request, legal=[-99]),
    ]
    for invalid in bad_requests:
        with pytest.raises(ValueError, match="gakumas-engine"):
            list(events(invalid, timeout=10))


def final_turn(floor, setup, score, hand, *, lost=(), statuses=(), plays=1):
    stage = {key: setup[key] for key in ("gimmick", "order", "counts", "objective")}
    opening = setup["opening"]
    turns = sum(stage["counts"]) + 3
    final_attribute = ("vocal", "dance", "visual")[stage["order"][0] - 1]
    snap = dict(
        settingId="p_exam_setting-1", produceId="tower", planType=opening["planType"],
        idolCardId=floors()[floor]["idol_card_id"], currentTurn=turns, limitTurn=turns,
        turnTargets=[""] * (turns - 1) + [final_attribute], playableValueAddCount=plays - 1,
        score=score, stamina=54, maxStamina=54, statusEffects=statuses,
        hand=[dict(c, playable=True) for c in hand], lost=lost, playedGuids=[c["guid"] for c in lost],
        gimmickIds=[stage["gimmick"]], statusEffectsCaptured=True,
        **{key + "BonusPermil": val for key, val in opening["attributePermils"].items()},
    )
    reply, = worker.events(dict(command="public", stage=stage, snapshot=snap,
                                legal=[*range(len(hand)), -1], worlds=1, budget_ms=100), timeout=10)
    return reply["action"]


@pytest.mark.parametrize(("ahead", "expected"), [(True, 1), (False, 0)])
def test_floor26_recovery_can_cost_a_star(ahead, expected):
    floor = "exam_card_play_aggressive-0001-stage_026"
    setup = setup_for(floor, "p_card-02-ido-3_127", 1, copies=1)
    assert setup["objective"]["debuffs_min"] == 2
    score = max(setup["objective"]["rivals"]) + (1 if ahead else -100_000)
    # わたしらしい色+ removes both penalties. This improves the next attack,
    # but forfeits the third star if we already beat the leading opponent.
    recover = setup["opening"]["deck"][0]
    attack, _ = _card(1, dict(id="p_card-00-act-0_001", upgrade_count=0))
    statuses = [dict(className=kind + "StatusEffect", type=kind, value=value, turn=-1,
                     isTurnLimited=False, isPassingTurnStart=True)
                for kind, value in (("LessonParameterMultipleDown", 200), ("StaminaConsumptionAddFix", 2))]
    assert final_turn(floor, setup, score, [recover, attack], statuses=statuses, plays=2) == expected


@pytest.mark.parametrize(("already_lost", "ahead", "expected"), [
    (4, True, 0),   # can still spend one SSR
    (5, True, -1),  # playing would forfeit the third star
    (6, True, 0),   # the condition is already out of reach
    (5, False, 0),  # tied for first is not a win, maximize points within two stars
])
def test_floor27_lost_ssr_limit_before_score(already_lost, ahead, expected):
    setup = setup_for(LOST, FIREWORK, 1)
    assert setup["objective"]["lost_ssr_max"] == 5
    score = max(setup["objective"]["rivals"]) + int(ahead)
    hand, *other = setup["opening"]["deck"]
    assert final_turn(LOST, setup, score, [hand], lost=other[:already_lost]) == expected
