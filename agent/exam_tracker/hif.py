"""HIF opening evidence from the current host. No screen reads, replay or policy calls."""

from __future__ import annotations

import json
from collections import Counter, deque, defaultdict

from agent.route.chinai77_state_master import customizations
from agent.live_decision.live_core.rules import native_drink_ids

from .evidence import _HIF, face_key, public_card

_AXES = ("Vo", "Da", "Vi")
_KEYS = ("1", "2", "3")
_EDITS = {"CARD_ACQUIRE", "CARD_DELETE", "CARD_CHANGE", "CARD_UPGRADE", "CARD_CUSTOMIZE"}


def _branches(row):
    data = row.get("customize", row.get("customizes", row.get("cz", ())))
    return tuple(sorted(map(tuple, customizations(data))))


def _form(row):
    cid, up = row.get("card_id"), row.get("upgrade")
    if not isinstance(cid, str) or not cid or type(up) is not int or up < 0:
        raise ValueError("hif_unknown_face")
    parts = _branches(row)
    return cid, up, (parts or None) if row.get("customized") else parts


def _matches(deck, signatures):
    """A checked badge can stand in for one branch, never break a tie between different branches."""
    if len(deck) != len(signatures):
        return False
    choices = defaultdict(set)
    for (cid, up, parts), (actual, grade, known) in zip(deck, signatures, strict=True):
        if (cid, up) != (actual, grade):
            return False
        if parts is None and known:
            choices[cid, up].add(known)
        elif parts != known:
            return False
    return all(len(options) == 1 for options in choices.values())


def _edit(deck, event):
    """Replay only settled, unambiguous edits after a complete deck-list read."""
    kind, args = event.kind, event.args
    if event.confirmed is False or not (event.origin == "action" or event.origin == "observed" and event.confirmed is True):
        return False
    if kind not in ("CARD_ACQUIRE", "SHOP_BUY"):
        prefix = "remove_" if kind == "CARD_CHANGE" else ""
        cid, up = args.get(prefix + "card_id"), args.get(prefix + "upgrade")
        matches = [i for i, (c, u, _) in enumerate(deck) if c == cid and up in (None, u)]
        index = args.get("deck_index")
        if index is None and len(matches) == 1:
            index, = matches
        if type(index) is not int or index not in matches:
            return False
        old = deck[index]
        if kind in ("CARD_DELETE", "CARD_CHANGE"):
            deck.pop(index)
        elif kind == "CARD_UPGRADE" and old[1] == 0:
            deck[index] = (cid, 1, old[2])
        elif kind == "CARD_CUSTOMIZE" and args.get("customize_id") and old[2] is not None:
            levels = dict(old[2])
            key = args["customize_id"]
            levels[key] = levels.get(key, 0) + args.get("levels", 1)
            deck[index] = (cid, old[1], _branches({"customize": levels}))
        else:
            return False
    if kind in ("CARD_ACQUIRE", "CARD_CHANGE", "SHOP_BUY"):
        if not args.get("card_id") or type(args.get("upgrade")) is not int:
            return False
        deck.append(_form(args))
    return True


def _order(state, signatures):
    """Only production inventory screens establish deckProduceCardIndex.

    _reconcile_produce re-emits the *previous* array on a zone match, and
    also changes the field's source to screen. Neither proves its origin.
    """
    unknown = "produce.deck", False
    if (state.produce.get("deck_size") != len(signatures)
            or {"produce.deck", "produce.deck_size"}.intersection(state.pending_review)
            or state.field_status.get("produce.deck") in ("unknown", "pending")):
        return unknown
    edits = []
    for event in reversed(state.ledger):
        kind, args = event.kind, event.args
        if kind == "DECK_REVIEW":
            origin = args.get("source")
            values = args.get("deck") or ()
            if origin == "exam_zones":
                continue
            if (event.origin == "review" and event.confirmed is True and origin in (None, "menu_review", "dialog_grid")
                    and values and args.get("deck_size") == len(values) and not args.get("guessed")
                    and all(type(c.get("customized")) is bool or _branches(c) for c in values)):
                deck = list(map(_form, values))
                if all(_edit(deck, e) for e in reversed(edits)) and _matches(deck, signatures):
                    return origin or "deck_list", True
            return unknown
        if kind == "PRODUCE_START" or kind in ("CARD_AUTO_PROCESS", "UNMODELED_CHANGE") and "deck" in str(args.get("field", "deck")):
            return unknown
        if kind in _EDITS or kind == "SHOP_BUY" and args.get("card_id"):
            edits.append(event)
    return unknown


def _signatures(rows, rules):
    # The campaign may have recovered a unique memory branch after a list
    # read. Never take its sorted fallback after a failed zone reconciliation.
    confirmed = getattr(rules, "chinai77_deck", ())
    if confirmed and len(confirmed) != len(rows):
        raise ValueError("hif_deck_review_mismatch")
    signatures = []
    for row, proof in zip(rows, confirmed or rows, strict=True):
        cid, up, original = _form(row)
        actual, grade, parts = _form(proof)
        if ((actual, grade) != (cid, up) or parts is None or original is None and not parts
                or original is not None and original != parts or row.get("customized") is False and parts):
            raise ValueError("hif_branch_unresolved")
        signatures.append((cid, up, parts))
    return signatures


def _instances(session, request, observation, signatures, proof):
    """Match by full permanent face, never by hand position or native draw order."""
    if getattr(session, "chinai77_binding_error", None):
        raise ValueError("hif_branch_unresolved")
    belief = request.state.deck
    if proof is None:
        # The observer passes the projection it just built. Direct offline
        # callers can use the same canonical projection from a native host.
        from .shadow import _instance_evidence

        proof = _instance_evidence(json.loads(session.native.export_json()), session.rules)
    by_id = {}
    for zone, members in (("hand", belief.hand), ("deck", belief.draw_pile)):
        guids = proof["zones"][zone]
        actual = [c.instance_id for c in members]
        cards = observation[zone]
        if zone != "hand":
            cards = sorted(cards, key=lambda c: face_key(public_card(c)))
        if (zone == "hand" and actual != guids) or Counter(actual) != Counter(guids):
            raise ValueError("hif_visible_deck_mismatch")
        for guid, card in zip(guids, cards, strict=True):
            if guid in by_id or not isinstance(guid, str) or not guid:
                raise ValueError("hif_instance_conflict")
            extra = proof["modifiers"].get(guid, {})
            grade = card["u"] - extra.get("tmp", 0) - len(extra.get("supports", ()))
            parts = tuple(sorted(map(tuple, customizations(card.get("c", ())))))
            by_id[guid] = card["id"], grade, parts
    refs = [ref.instance_id for ref in belief.all_cards]
    if (len(refs) != len(by_id) or set(refs) != by_id.keys() or len(refs) != len(signatures)
            or proof["modifiers"].keys() - by_id.keys()):
        raise ValueError("hif_incomplete_deck")
    groups = defaultdict(deque)
    for guid in refs:
        groups[by_id[guid]].append(guid)
    if Counter(signatures) != {k: len(v) for k, v in groups.items()}:
        raise ValueError("hif_deck_signature_mismatch")
    # Equivalent copies use the host's stable formation handles. When a
    # review rebuilt them from a sorted list, that tie cannot prove identity.
    repeated = any(len(group) > 1 for group in groups.values())
    ids = [groups[signature].popleft() for signature in signatures]
    return ids, not repeated or ids == refs


def _placed(master, signature):
    """Hiro ExamCard.is_initial before temporary upgrades and in-exam growth."""
    cid, grade, parts = signature
    base = master.get("ProduceCard", cid, grade)
    if not base or type(base.get("isInitial")) is not bool:
        return None
    initial = base["isInitial"]
    for key, count in parts:
        from gakumas_exam.grow import GT

        # Master.customize builds an index over the entire table on first use.
        # Use the same (id, current count) via the already open catalogue.
        choices = [r for r in master.catalog.by_id("ProduceCardCustomize", key) if r["customizeCount"] == count]
        if len(choices) != 1:
            return None
        for effect in choices[0].get("produceCardGrowEffectIds", ()):
            grow = master.get("ProduceCardGrowEffect", effect)
            if not grow or type(grow.get("effectType")) is not int:
                return None
            initial |= grow["effectType"] == GT["InitialAdd"]
    return initial


def _supports(host, produce):
    """Only use levels and rates already resolved in this campaign."""
    from agent.route.chinai77 import current_campaign

    campaign = current_campaign()
    observed = produce.get("supports") or ()
    rates, levels = {}, {}
    if campaign is not None and campaign.trace is not None and campaign.trace is host.session.trace:
        tracker = campaign.tracker
        team = tracker._facts.get("supports", ())
        rates = tracker._support_cache
        levels = {row["id"]: row["level"] for row in team}
        for row in observed:
            sid = row.get("support_card_id") or row.get("id")
            if levels and (sid not in levels or (row.get("level_now") or row.get("level")) not in (None, levels[sid])):
                raise ValueError("hif_support_conflict")
        if len(observed) < len(team):
            observed = team
    result = []
    for row in observed:
        sid = row.get("support_card_id") or row.get("id")
        lv = row.get("level_now") or row.get("level") or levels.get(sid)
        cached = rates.get((sid, lv), (None,))[0]
        permil = row.get("permil", cached)
        if cached is not None and cached != permil:
            raise ValueError("hif_support_rate_conflict")
        if isinstance(sid, str) and sid and type(permil) is int and 0 <= permil <= 1000:
            result.append(dict(support_card_id=sid, permil=permil))
    if len(observed) > 6:
        raise ValueError("hif_support_count")
    return result


def _items(rules, produce, missing, host, observation):
    # Preserve the production acquisition order. HUD recognition may add
    # missing ordinary items, but cannot prove their insertion positions.
    wires = [wire for _, wire in rules.items]
    inventory = produce.get("items")
    items, main = [], []
    for wire in inventory or ():
        if wire.startswith("customize_pitem-"):
            item = rules.master.get("ProduceCustomizeItem", wire)
            if item is None:
                missing.append("custom_item")
                continue
            for effect_id in item.get("produceEffectIds", ()):
                effect = rules.master.get("ProduceEffect", effect_id)
                if not effect:
                    missing.append("custom_effect")
                elif effect.get("produceEffectType") == 127 and effect.get("produceExamStatusEnchantId"):
                    main.append(effect["produceExamStatusEnchantId"])
                    # Hiro applies the permanent effect once per reaction.
                    # Its ID alone does not establish this run's reaction count.
                    missing.append("custom_item_reactions")
        else:
            items.append(wire)
    if inventory is None or Counter(items) != Counter(wires):
        missing.append("item_inventory")
        items.extend((Counter(wires) - Counter(items)).elements())
    charges = {wire: getattr(host, "item_uses", {}).get(key) for key, wire in rules.items}
    installed = set()
    for wire in items:
        item = rules.master.get("ProduceItem", wire)
        if not item:
            missing.append("item_master")
            continue
        for key in item["produceItemEffectIds"]:
            effect = rules.master.get("ProduceItemEffect", key)
            if not effect:
                missing.append("item_effect")
                continue
            enchant = effect.get("produceExamStatusEnchantId")
            if enchant:
                installed.add(enchant)
                if charges.get(wire) not in (None, effect.get("effectCount")):
                    missing.append("item_charges")
    if any(key.startswith("enchant-p_item_effect_") and key not in installed for key, *_ in observation.get("ench", ())):
        missing.append("item_enchants")
    return items, main


def capture(host, native_session, request, observation, stage, *, proof=None) -> dict:
    """Extract an independent, seed-free HIF loadout and its evidence limits."""
    exam, num = observation["exam"], observation["num"]
    state, rules, entry = host.session.state, native_session.rules, host.entry
    produce = state.produce or {}
    sources = getattr(state, "sources", {})
    used = ("produce.deck", "produce.params", "produce.mode", "produce.items", "produce.supports", "produce.max_stamina")
    if any(source.origin == "save" and key.startswith(used) for key, source in sources.items()):
        raise ValueError("hif_nonpublic_source")
    if (stage not in _HIF or stage != host.label or _HIF[stage] != (entry.produce, entry.round_key)
            or (exam["produce"], exam["step"], exam["idol"]) != (entry.produce, "AUDITION_" + entry.round_key.upper(), entry.idol)
            or produce.get("mode") != entry.produce or getattr(host, "recovered_position", None) is not None
            or request.state.turn != 1 or exam["turn"] != 1 or num["plays"] or observation.get("played")
            or native_session.native.exam_card_play_count or any(observation[k] for k in ("grave", "hold", "lost"))):
        raise ValueError("hif_not_fresh_opening")
    rows = [c for c in produce.get("deck") or () if not c.get("deleted")]
    if not rows:
        raise ValueError("hif_no_production_deck")
    signatures = _signatures(rows, rules)
    source, verified = _order(state, signatures)
    instances, unique = _instances(native_session, request, observation, signatures, proof)
    placed = [_placed(rules.master, sig) for sig in signatures]
    params = tuple((produce.get("params") or {}).get(k) for k in _AXES)
    permils = tuple(exam["permil"])
    drinks = native_drink_ids(rules.drink_forms, request.drink_slots)
    if (entry.parameters is not None and tuple(entry.parameters) != params or tuple(native_session.multipliers) != permils
            or len(permils) != 3 or any(type(v) is not int or v <= 0 for v in (*params, *permils))
            or not 0 <= num["stamina"] <= num["max_stamina"] or num["max_stamina"] != entry.max_stamina
            or (num["stamina"], num["max_stamina"]) != (request.state.stamina, request.state.max_stamina)
            or drinks != list(observation["drinks"])):
        raise ValueError("hif_resources_mismatch")
    missing = []
    items, main = _items(rules, produce, missing, host, observation)
    supports = _supports(host, produce)
    if len(supports) != 6 or len({c["support_card_id"] for c in supports}) != 6:
        missing.append("support_cards")
    enchants = getattr(rules, "start_enchants", None)
    if enchants is None:
        missing.append("memory_enchants")
    if any(not isinstance(key, str) or not key for key in (entry.idol, *items, *main, *drinks, *(enchants or ()))):
        raise ValueError("hif_unknown_resource")
    if None in placed:
        missing.append("placed")
    measured = (getattr(host, "opening_panel", None) or {}).get("permil") or {}
    if getattr(sources.get("produce.params"), "origin", None) != "screen":
        missing.append("parameter_source")
    if tuple(measured.get(k) for k in _AXES) != permils:
        if entry.parameters is None:
            raise ValueError("hif_unbound_parameters")
        missing.append("score_bonus_permils")
    if any(field.startswith(("produce.params", "produce.items", "produce.supports")) for field in state.pending_review):
        missing.append("pending_resources")
    if any("customized" not in row and not _branches(row) for row in rows):
        missing.append("customization_badges")
    document = dict(
        schema="gkms.hif_loadout.v1", idol_card_id=entry.idol, produce_id=entry.produce, round=entry.round_key,
        parameters=dict(zip(_KEYS, params, strict=True)), score_bonus_permils=dict(zip(_KEYS, permils, strict=True)),
        starting_stamina=num["stamina"], max_stamina=num["max_stamina"], include_produce_default=False,
        deck_cards=[dict(produce_card_id=cid, current_upgrade_count=up,
                         customizes=[dict(id=k, customize_count=n) for k, n in parts]) for cid, up, parts in signatures],
        produce_item_ids=items, drink_ids=drinks, support_cards=supports, main_item_enchant_ids=main,
        memory_ability_ids=[], lesson_start_enchant_ids=list(enchants or ()), research_card_ids=[],
    )
    resources_verified = not missing
    if not verified:
        missing.append("original_order")
    if not unique:
        missing.append("instance_mapping")
    return dict(loadout=document, order_source=source, order_verified=verified and unique, instances=instances,
                placed=placed, resources_verified=resources_verified, missing=list(dict.fromkeys(missing)))
