"""Snapshot the Tower formation before shuffling, without consulting a device."""

import sys
import json
import subprocess
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
from collections import Counter

_GIMMICK = "produce_exam_gimmick_effect_group_id"


def _binding(host, loadout, rules):
    stage = rules.stage
    if stage is None:
        raise ValueError("tower_stage_unread")
    bound = getattr(host, "rust_stage", None) or getattr(rules, "formation_stage", None)
    if bound is None:
        # A second (possibly cold) master lookup in the action loop cannot
        # repair a floor which the formation reader could not identify.
        raise ValueError("tower_stage_unbound")
    exam = bound["exam"]
    if (
        bound["layer"] != loadout.overview.layer
        or bound["turns"] != loadout.overview.turns
        or stage.identity != exam[_GIMMICK]
        or Counter(item["id"] for item in stage.fixed_items) != Counter(exam["produce_item_ids"])
    ):
        raise ValueError("tower_stage_mismatch")
    return bound


def _formation(host, session, request, loadout):
    # Maa appends newly identified cards after the basic cards for partial
    # decks. Even when this clears session.unread_formation_cards, the
    # missing physical slot still cannot be reconstructed from a sorted pile.
    if (
        getattr(host, "unread_formation_cards", 0) != 0
        or session.unread_formation_cards != 0
        or any(card.card_id is None for card in loadout.cards)
    ):
        raise ValueError("tower_incomplete_formation")
    ids = tuple(host.deck_ids)
    basic = loadout.idol.initial_cards
    count = len(loadout.cards)
    if not count or not basic or len(ids) != count + len(basic) or ids[:count] != tuple(card.card_id for card in loadout.cards):
        raise ValueError("tower_deck_mismatch")
    instances = [f"formation:{i}" for i in range(len(ids))]
    refs = request.state.deck.all_cards
    if len(refs) != len(ids) or {ref.instance_id: ref.card_id for ref in refs} != dict(zip(instances, ids, strict=True)):
        raise ValueError("tower_instance_mismatch")
    wanted = set(ids)
    forms = {}
    for face, aliases in session.rules.cards.items():
        for cid in aliases:
            if cid in wanted:
                if cid in forms and forms[cid] != face:
                    raise ValueError("tower_ambiguous_form")
                forms[cid] = face
    if forms.keys() != wanted:
        raise ValueError("tower_missing_form")
    faces = tuple(forms[cid] for cid in ids)
    if faces[count:] != tuple(basic) or any(face[1] != int(card.upgraded) for face, card in zip(faces[:count], loadout.cards, strict=True)):
        raise ValueError("tower_formation_grade_mismatch")
    return instances, faces


def capture(host, native_session, request, observation, stage) -> dict:
    """Copy only previously read opening data. The log label is not the floor."""
    loadout = host.loadout
    overview = loadout.overview
    exam = observation["exam"]
    rules = native_session.rules
    if (
        type(overview.layer) is not int
        or overview.layer <= 0
        or exam["produce"] != "tower"
        or exam["idol"] != loadout.idol.idol_card_id
        or exam["turn"] != 1
        or observation["num"]["plays"]
        or request.state.turn != 1
        or exam["limit"] != overview.turns
        or observation["num"]["max_stamina"] != overview.max_stamina
        or tuple(exam["permil"]) != tuple(overview.multiplier_permils)
    ):
        raise ValueError("tower_opening_mismatch")

    instances, faces = _formation(host, native_session, request, loadout)
    binding = _binding(host, loadout, rules)
    fixed = binding["exam"]["produce_item_ids"]
    items = [wire for _, wire in rules.items]
    if Counter(item for item in items if item.startswith("pitem_tower_")) != Counter(fixed):
        raise ValueError("tower_fixed_items_mismatch")
    source = getattr(loadout, "document", None)
    document = {
        "schema": "gkms.exam_loadout.v1",
        "produce_id": "tower",
        "round": "final",
        "tower_id": binding["tower_id"],
        "layer": overview.layer,
        "mechanic": binding["mechanic"],
        "idol_card_id": loadout.idol.idol_card_id,
        "exam": binding["exam"],
        "max_stamina": overview.max_stamina,
        "starting_stamina": overview.max_stamina,
        "score_bonus_permils": dict(zip(("1", "2", "3"), overview.multiplier_permils, strict=True)),
        "drink_ids": list(observation["drinks"]),
    }
    if source is not None:
        # bind_engine_deck has checked this document against the formation.
        # Keep each instance's own branches, even for two identical faces.
        if (
            any(source.get(key) != value for key, value in document.items())
            or source["produce_item_ids"] != items
            or tuple((row["id"], row["upgrade_count"]) for row in source["produce_cards"]) != faces
        ):
            raise ValueError("tower_engine_document_mismatch")
        document = source
    else:
        # The ordinary reader supplies fixed items first, whereas read_formation
        # puts them after the memory slots. It never reads customization badges.
        memory = [item for item in items if not item.startswith("pitem_tower_")]
        document["produce_item_ids"] = [*memory, *fixed]
        document["produce_cards"] = [{"id": cid, "upgrade_count": grade} for cid, grade in faces]
    return {
        "document": deepcopy(document),
        "order_source": "engine_loadout" if source is not None else "tower_formation",
        "order_verified": True,
        "instances": instances,
        "resources_verified": source is not None,
        "missing": [] if source is not None else ["customizations"],
    }


def prepare(document) -> dict | None:
    """Resolve GE on the thread that owns the pinned Hiro catalogue."""
    from .evidence import tower_loadout

    try:
        from agent.idol_road_search.setup import checked_setup

        _, setup, _ = checked_setup(document)
    except ImportError:
        return None
    return tower_loadout(SimpleNamespace(setup=setup, document=document))


def prepare_isolated(document, *, runner=None):
    """Run the original checked_setup once per attempt, away from Maa's cached SQLite handle."""
    script = Path(__file__).resolve()
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    try:
        result = (runner or subprocess.run)(
            [sys.executable, "-I", "-B", "-X", "utf8", str(script)],
            cwd=script.parents[2],
            input=json.dumps(document, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            check=True,
        )
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        # Drop the optional setup for this attempt. Retain the public replay
        # without relaunching a failed catalogue lookup on every observation.
        return None


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(root / "agent")]
    from agent.exam_tracker.tower import prepare as prepare_opening

    json.dump(prepare_opening(json.load(sys.stdin)), sys.stdout, allow_nan=False)
