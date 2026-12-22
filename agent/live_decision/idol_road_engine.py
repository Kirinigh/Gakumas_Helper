"""Ordinary Tower play with the public engine. No seed search or recorded moves."""

from collections import defaultdict
from dataclasses import dataclass

from .idol_road_battle import IdolRoadLoadout
from .idol_road_formation import FormationCard, FormationOverview, formation_idol_from_card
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
    from agent.idol_road_search.formation import read_formation

    def report(message):
        battle.log(dict(event='idol_road_engine_formation', message=message))

    document = read_formation(battle, target=getattr(battle, 'target_idol', ''), layer=0, report=report)
    observed = getattr(battle, '_observed_formation', None)
    if observed is None:
        raise ValueError('idol_road_engine_formation_unverified')
    return engine_formation(document, tower_game_day(), observed=observed)


def engine_formation(document, day, *, observed=None):
    """Translate the exact two-page reading into the regular Hiro Tower host."""
    from agent.idol_road_search.setup import build_setup
    from agent.idol_road_search.stage import catalog
    from agent.idol_road_search.store import fingerprint
    from agent.idol_road_search.formation import gallery_faces

    if day != tower_game_day():
        raise ValueError('idol_road_engine_resume_unverified')
    source = catalog()
    stage = source.validate(document)
    if observed is not None and observed != (day, fingerprint(document)):
        raise ValueError('idol_road_engine_formation_unverified')
    if not stage.config_bound and observed is None:
        raise ValueError('idol_road_engine_stage_unbound')
    # Reuse the pack reader's branch, grade and per-card limit validation.
    # Do not use its opening to deal cards or infer the hidden order.
    setup, _ = build_setup(document)
    row = source.idols[document['idol_card_id']]
    idol = formation_idol_from_card(row, source.master.rows('ExamInitialDeck'))
    items = tuple(document['produce_item_ids'])
    if (not idol or not idol.initial_cards or len(set(items)) != len(items)
            or document.get('drink_ids') or document['starting_stamina'] != document['max_stamina']):
        raise ValueError('idol_road_engine_formation_unverified')
    overview = FormationOverview(stage.layer, source.names[row['characterId']], row['name'],
        source.master.battle_config(stage.config)['turn'],
        tuple(document['score_bonus_permils'][str(i)] for i in (1, 2, 3)),
        document['max_stamina'], 2, None, None, idol.plan)
    aliases = defaultdict(list)
    for key, face in gallery_faces(idol.plan).items():
        aliases[face].append(str(key))
    cards = []
    rows = document['produce_cards']
    count = len(rows) - len(idol.initial_cards)
    if count <= 0:
        raise ValueError('idol_road_engine_formation_unverified')
    growth_by_face = defaultdict(set)
    for i, (entry, card) in enumerate(zip(rows, setup['opening']['deck'], strict=True)):
        face = entry['id'], entry['upgrade_count']
        growth_by_face[face].add((card['customizeCount'], tuple(card['customizeGrowEffectIds'])))
        if i >= count:
            if face != idol.initial_cards[i - count] or entry.get('customizes'):
                raise ValueError('idol_road_basic_deck_identity_unmapped')
        else:
            if len(aliases[face]) != 1:
                raise ValueError('idol_road_formation_has_unread_or_unsupported_card')
            cards.append(FormationCard(i // 6, i % 6, aliases[face][0], bool(face[1])))
    mixed = frozenset(f'formation:{i}' for i, row in enumerate(rows)
                      if len(growth_by_face[row['id'], row['upgrade_count']]) > 1)
    return EngineLoadout(overview, idol, tuple(cards), day, document, observed, mixed), {}, items, stage.gimmick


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
