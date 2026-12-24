"""Ordinary Tower play with the public engine. No seed search or recorded moves."""

from functools import lru_cache
from collections import defaultdict
from dataclasses import dataclass

from .idol_road_battle import IdolRoadLoadout
from .idol_road_navigation import tower_game_day


def require_public_engine():
    """Reject an old worker or an unreadable pack before any challenge input."""
    from agent.idol_road_search.worker import events, engine_paths

    from .high_score.policy_factory import build_battle_policy

    try:
        if not callable(build_battle_policy('gakumas-engine', backend='native').open_search):
            raise ValueError('idol_road_engine_unavailable')
        engine_paths()
        replies = list(events({'command': 'capabilities'}, timeout=10))
    except (ImportError, OSError, ValueError) as error:
        raise ValueError('idol_road_engine_unavailable') from error
    if (len(replies) != 1 or not isinstance(replies[0], dict)
            or set(replies[0]) != {'public'} or replies[0]['public'] is not True):
        raise ValueError('idol_road_engine_unavailable')


@dataclass(frozen=True)
class EngineLoadout(IdolRoadLoadout):
    # Keep the observation with the same process and active attempt, outside the importable document.
    day: str
    document: dict
    observed: tuple[str, str] | None = None
    mixed_instances: frozenset[str] = frozenset()

    def check_visible_instances(self, slots):
        # The normal hand reader exposes face and grade only. Do not assign a
        # visibly ambiguous copy by formation order when it actually appears.
        if self.mixed_instances and any(guid in self.mixed_instances for guid, _ in slots):
            raise ValueError('idol_road_engine_customization_ambiguous')


def read_engine_formation(battle):
    from agent.idol_road_search.store import fingerprint
    from agent.idol_road_search.formation import read_formation

    def report(message):
        battle.log(dict(event='idol_road_engine_formation', message=message))

    day = tower_game_day()
    document = read_formation(battle, target=getattr(battle, 'target_idol', ''), layer=0, report=report)
    if day != tower_game_day():
        raise ValueError("读取编成期间已跨过北京时间 04:00，请重新识别编成")
    return engine_formation(document, day, observed=(day, fingerprint(document)))


@lru_cache(maxsize=3)
def gallery_faces(plan):
    """Join source CSV or packaged gallery metadata to one official ID and exact grade."""
    from agent.idol_road_search.setup import official_cards

    from .idol_road_formation import _PLANS, load_formation_thumbnail_matcher

    matcher = load_formation_thumbnail_matcher()
    result = {}
    for cid, row in matcher.cards.items():
        if row["plan"] not in ("free", plan.value.lower()):
            continue
        if type(row["upgraded"]) is not bool:
            continue
        grade = int(row["upgraded"])
        face = (row["internal_id"], grade)
        master = official_cards().get(face)
        if master is None or face[1] != grade:
            continue
        expected = "free" if master["planType"] == "ProducePlanType_Common" else plan.value.lower()
        if row["plan"] != expected or (expected != "free" and _PLANS.get(master["planType"]) != plan):
            continue
        if row.get("asset_id") != master["assetId"]:
            continue
        result[cid] = face
    return result


def formation_loadout(doc, faces, turns):
    """Build the ordinary strategy's visible slots from the engine opening."""
    from agent.idol_road_search.setup import official_cards
    from agent.idol_road_search.stage import catalog

    from .idol_road_formation import FormationCard, FormationOverview, formation_idol_from_card

    source = catalog()
    row = source.idols[doc["idol_card_id"]]
    idol = formation_idol_from_card(row, source.master.rows("ExamInitialDeck"))
    if not idol or not idol.initial_cards:
        raise ValueError("无法确认主回忆的基础卡组")
    count = len(faces) - len(idol.initial_cards)
    if (count <= 0 or tuple(faces[count:]) != idol.initial_cards
            or any(card.get("customizes") for card in doc["produce_cards"][count:])):
        raise ValueError("基础卡组与主回忆不符")
    overview = FormationOverview(doc["layer"], source.names[row["characterId"]], row["name"], turns,
                                 tuple(doc["score_bonus_permils"][str(i)] for i in (1, 2, 3)),
                                 doc["max_stamina"], 2, None, None, idol.plan)
    aliases = defaultdict(list)
    for key, face in gallery_faces(idol.plan).items():
        aliases[face].append(str(key))
    cards = []
    for i, face in enumerate(faces[:count]):
        forms = aliases[face]
        if len(forms) != 1:
            raise ValueError(f"无法确定 {official_cards()[face]['name']} 的图像编号")
        cards.append(FormationCard(i // 6, i % 6, forms[0], bool(face[1])))
    return IdolRoadLoadout(overview, idol, tuple(cards))


def recheck_formation(battle, document, *, report):
    """Re-read both pages after planning. A matching floor alone cannot authorize a challenge."""
    from agent.idol_road_search.stage import catalog
    from agent.idol_road_search.store import fingerprint
    from agent.idol_road_search.formation import read_formation

    source = catalog()
    source.validate(document)
    day = tower_game_day()
    expected = fingerprint(document)
    target = source.names[source.idols[document["idol_card_id"]]["characterId"]]
    current = read_formation(battle, target=target, layer=document["layer"], report=report)
    if day != tower_game_day() or fingerprint(current) != expected:
        raise ValueError("挑战前编成已改变，请重新识别并保存编成")


def engine_formation(document, day, *, observed=None):
    """Translate the exact two-page reading into the regular Hiro Tower host."""
    from agent.idol_road_search.setup import checked_setup
    from agent.idol_road_search.store import fingerprint

    if day != tower_game_day():
        raise ValueError('idol_road_engine_resume_unverified')
    stage, setup, _ = checked_setup(document)
    if observed is not None and observed != (day, fingerprint(document)):
        raise ValueError('idol_road_engine_formation_unverified')
    if not stage.config_bound and observed is None:
        raise ValueError('idol_road_engine_stage_unbound')
    items = tuple(document['produce_item_ids'])
    if (len(set(items)) != len(items) or document.get('drink_ids')
            or document['starting_stamina'] != document['max_stamina']):
        raise ValueError('idol_road_engine_formation_unverified')
    deck = setup['opening']['deck']
    faces = tuple((card['id'], card['upgradeCount']) for card in deck)
    loadout = formation_loadout(document, faces, sum(setup['counts']) + 3)
    growth_by_face = defaultdict(set)
    for face, card in zip(faces, deck, strict=True):
        growth_by_face[face].add((card['customizeCount'], tuple(card['customizeGrowEffectIds'])))
    mixed = frozenset(f'formation:{i}' for i, face in enumerate(faces) if len(growth_by_face[face]) > 1)
    engine = EngineLoadout(loadout.overview, loadout.idol, loadout.cards, day, document, observed, mixed)
    return engine, {}, items, stage.gimmick


def observed_engine_binding(loadout):
    """Use only this run's resolved formation when Hiro has no fixed row for its mechanic."""
    from agent.idol_road_search.stage import catalog
    from agent.idol_road_search.store import fingerprint

    source = catalog()
    stage = source.validate(loadout.document)
    if stage.config_bound or loadout.observed != (tower_game_day(), fingerprint(loadout.document)):
        raise ValueError('idol_road_engine_stage_unbound')
    binding = source.observed_binding(stage)
    if binding is None:
        raise ValueError('idol_road_engine_stage_unbound')
    return binding


def bind_engine_deck(rules, loadout, deck_ids, binding):
    from .idol_road_native import tower_creation_pools

    document = loadout.document
    if (binding is None or rules.stage is None
            or rules.stage.identity != document['exam']['produce_exam_gimmick_effect_group_id']
            or any(binding[key] != document[key] for key in ('tower_id', 'layer', 'mechanic', 'exam'))
            or [wire for _, wire in rules.items] != document['produce_item_ids']):
        raise ValueError('idol_road_engine_stage_unbound')
    rows = document['produce_cards']
    overrides = []
    for cid, entry in zip(deck_ids, rows, strict=True):
        face = entry['id'], entry['upgrade_count']
        if cid not in rules.cards.get(face, ()):
            raise ValueError('idol_road_engine_formation_unverified')
        # Match setup._card even when the tooltip lists the branches in a
        # different order. Keep the original reading intact for the recheck.
        counts = {opt['id']: opt['customize_count'] for opt in entry.get('customizes', ())}
        options = rules.master.card(*face)['produceCardCustomizeIds']
        if counts.keys() - set(options):
            raise ValueError('idol_road_engine_formation_unverified')
        overrides.append([(branch, counts[branch]) for branch in options if branch in counts])

    def apply_customizations(_rules, deck):
        for i, (card, entry) in enumerate(zip(deck, rows, strict=True)):
            if (card.guid, card.card_id, card.base_upgrade) != (
                    f'formation:{i}', entry['id'], entry['upgrade_count']):
                raise ValueError('idol_road_engine_formation_unverified')
            card.custom_override = [{'id': key, 'count': count} for key, count in overrides[i]] or None

    rules.prepare_opening_deck = apply_customizations
    rules.tower_creation_pools = tower_creation_pools(loadout.idol.plan)
