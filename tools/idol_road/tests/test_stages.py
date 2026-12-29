"""Integration tests for the pinned master and locally built Tower worker."""

import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import pytest

from agent.idol_road_search.stage import EFFECTS, StageReading, catalog
from agent.idol_road_search.engine import Move, TowerEngine
from agent.idol_road_search.search import search
from agent.live_decision.idol_road_card_rules import bind_tower_stage, tower_stage_timeline


def test_stage_bindings():
    source = catalog()
    tables = source.tables
    master = source.master
    representative = {source.idol_key(key)[:2]: key for key in source.idols}
    checked_schedules = set()
    for tower, layer in sorted(source.layers):
        for mechanic, _ in EFFECTS.values():
            key = tower, mechanic
            group = f"p_npc_group-{tower}-{mechanic}-stage_{layer:03d}"
            variants = master.gimmick_variants("tower_001", mechanic, layer)
            if not variants or not master.npc_group(group) or key not in representative:
                raise ValueError(f"Missing Tower master binding for {key} {layer}")
            for identity in variants:
                if identity in checked_schedules:
                    continue
                observed = tower_stage_timeline(layer, identity)
                matched = bind_tower_stage(layer, observed)
                if not matched or matched.identity != identity:
                    raise ValueError(f"Unresolved timeline {identity}")
                checked_schedules.add(identity)
            bound = tables.layer_exam(tower, layer, mechanic)
            exam = bound["exam"]
            config = exam.get("produce_exam_battle_config_id")
            if config:
                items = exam["produce_item_ids"]
                read = StageReading(
                    representative[key], layer, bound["turns"], (1000, 1000, 1000), None,
                    exam["produce_exam_gimmick_effect_group_id"], tuple(source.fixed_assets[item] for item in items),
                )
                stage = source.resolve(read)
                if stage.exam() != exam:
                    raise ValueError(f"Conflicting binding {key} {layer}")
    assert checked_schedules == {name for variants in master._gimmicks().values() for name in variants}


def test_reverse_lookup():
    source = catalog()
    samples = [(400, 600, 850), (1500, 2300, 2800), (2500, 3000, 3900), (5000, 5000, 5000)]
    for parameters in samples:
        for config in source.configs:
            multipliers = source.tables.score_bonus_permils(config["id"], parameters)
            observation = StageReading("", 0, config["turn"], tuple(multipliers), parameters, None, ())
            result = source._config("tower_001", observation, None)
            assert result == config["id"]


def synthetic_formations():
    """One reproducible loadout per effect schedule, independent of any user archive."""
    source = catalog()
    tables = source.tables
    master = source.master
    idols = {source.idol_key(key)[:2]: key for key in source.idols}
    bindings = tables._bindings()
    for (family, mechanic, layer), variants in master._gimmicks().items():
        for variant in variants:
            bound = next((row for row in bindings.values() if row["gimmick"] == variant), None)
            if bound:
                tower = bound["tower_id"]
                config = master.battle_config(bound["battle_config"])
            else:
                # An unobserved battle configuration stays unknown. Inject a
                # synthetic test profile only here, never in the live resolver.
                tower = next(name for name, theme in idols if theme == mechanic
                             and (name, layer) in source.layers and (name, layer, theme) not in bindings)
                config = next(row for row in source.configs if row["turn"] == 18)
            fixed = tables.stage_items_for(variant, family, mechanic, layer)
            parameters = (1500, 2300, 2800)
            bonuses = tables.score_bonus_permils(config["id"], parameters)
            idol = idols[tower, mechanic]
            reading = StageReading(idol, layer, config["turn"], tuple(bonuses), parameters, variant,
                                   tuple(source.fixed_assets[item] for item in fixed))
            stage = source.resolve(reading)
            deck = ["p_card-00-act-0_001", "p_card-00-act-0_002", "p_card-00-men-0_003"] * 6
            deck.extend(master.idol_initial_cards(idol))
            yield dict(
                schema="gkms.exam_loadout.v1",
                tower_id=tower, layer=layer, mechanic=mechanic, exam=stage.exam(), produce_id="tower", round="final",
                idol_card_id=idol, produce_item_ids=fixed, starting_stamina=75, max_stamina=75,
                produce_cards=[dict(id=cid, upgrade_count=0) for cid in deck],
                score_bonus_permils=dict(zip(("1", "2", "3"), bonuses, strict=True)),
            )


def verify_search(document, seed):
    """Search from scratch and replay in a fresh engine, independent of the account archive."""
    engine = TowerEngine(document)
    objective = "stars" if document["layer"] in (26, 27) else "score"
    route = search(engine, seed, objective, 1, 2, previous=None, publish=lambda result: result,
                   check=lambda: None, report=lambda message: None)
    replay = TowerEngine(document)
    replay.verify(seed, route)
    state = replay.open(seed)
    for move in route.moves:
        state, menus = replay.advance(state, move)
        if len(menus) != len(move.choices):
            raise ValueError("选牌数量与动作不符")
    if replay.finish(state, route.moves) != route:
        raise ValueError("完整路线复演结果不符")


def _stage_results(check, cases):
    """All cases stay in the test. Parallelism only changes the host scheduling."""
    # Each synthetic search already uses two threads. Do not change its budget.
    default = min(6, max(1, (os.cpu_count() or 1) // 2))
    workers = int(os.environ.get("GKH_STAGE_TEST_PROCESSES", str(default)))
    if not 1 <= workers <= 8:
        raise ValueError("GKH_STAGE_TEST_PROCESSES must be between 1 and 8")
    if workers == 1:
        return Counter(map(check, cases))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return Counter(pool.map(check, cases))


def _verify_schedule(case):
    index, document = case
    engine = TowerEngine(document)
    seed = 8765432
    state = engine.open(seed)
    moves = []
    while not state.ended and len(moves) < 50:
        skip = Move(("end",))
        state, _ = engine.advance(state, skip)
        moves.append(skip)
    engine.verify(seed, engine.finish(state, moves))
    verify_search(document, seed + index * 271)
    return document["mechanic"]


def test_skip_and_search_each_schedule():
    """Exercise each distinct effect schedule with a synthetic deck and full SKIP replay."""
    cases = list(enumerate(synthetic_formations()))
    results = _stage_results(_verify_schedule, cases)
    assert sum(results.values()) == len(cases)
    assert set(results) == {mechanic for mechanic, _ in EFFECTS.values()}


def _verify_turn_count(case):
    config, doc, first_for_duration = case
    engine = TowerEngine(doc)
    state = engine.open(459021)
    if state.remain_turn != config["turn"]:
        raise ValueError(f"Wrong opening turn count for {config['id']}")
    while not state.ended:
        state, _ = engine.advance(state, Move(("end",)))
    if first_for_duration:
        verify_search(doc, 12345)
    return config["turn"]


def test_turn_counts():
    """Vary only the battle config to exercise even unobserved turn counts."""
    source = catalog()
    # Only an unbound synthetic floor can legitimately exercise arbitrary schedules.
    base = next(doc for doc in synthetic_formations() if not source.validate(doc).config_bound)
    seen = set()
    cases = []
    for config in source.configs:
        params = (1500, 2300, 2800)
        bonus = source.tables.score_bonus_permils(config["id"], params)
        doc = dict(base, exam=dict(base["exam"], produce_exam_battle_config_id=config["id"]),
                   score_bonus_permils=dict(zip(("1", "2", "3"), bonus, strict=True)))
        cases.append((config, doc, config["turn"] not in seen))
        seen.add(config["turn"])
    durations = _stage_results(_verify_turn_count, cases)
    assert durations == Counter(config["turn"] for config in source.configs)


def test_saved_stage_bindings_reject_config_substitution():
    """Exercise every schedule without a worker, including wrong configs with the same duration."""
    source = catalog()
    key = "produce_exam_battle_config_id"
    counts = Counter()
    for doc in synthetic_formations():
        stage = source.validate(doc)
        actual = source.tables.layer_exam(doc["tower_id"], doc["layer"], doc["mechanic"])["exam"]
        if not actual.get(key):
            assert not stage.config_bound
            counts["unbound"] += 1
            continue
        assert stage.config_bound and actual[key] == stage.config
        counts["known"] += 1
        turns = source.master.battle_config(stage.config)["turn"]
        for same in (True, False):
            wrong = next(row["id"] for row in source.configs if row["id"] != stage.config
                         and (row["turn"] == turns) == same and not row["isStaticTurnParameterType"])
            changed = dict(doc, exam={**doc["exam"], key: wrong})
            with pytest.raises(ValueError, match="战斗配置"):
                source.validate(changed)
            counts["same" if same else "different"] += 1
    assert counts == Counter(known=96, unbound=146, same=96, different=96)
