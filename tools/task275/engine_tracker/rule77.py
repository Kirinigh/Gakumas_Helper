"""Second opinion on a GKH replay. No search, game state import or policy handoff."""

from __future__ import annotations

from collections import Counter

from .evidence import _ZONES


def _face(solver, row):
    return (
        *solver.ident(row),
        tuple((c["id"], c["customize_count"]) for c in row.get("customizes", ())),
        tuple(row.get("dynamic_grow_effect_ids") or ()),
    )


def _mismatch(solver, session, obs):
    """Return the first incompatible field of the comparable subset."""
    view = session.observe()
    if session.finished:
        return "early_end"
    exam = obs["exam"]
    if session.turn != exam["turn"] or view["limit_turn"] != exam["limit"]:
        return "turn"
    if list(exam["permil"]) != [session.config.audition_permils[i] for i in (1, 2, 3)]:
        return "multipliers"
    schedule = session.deck.turn_parameter_types
    if any(t is not None and (i >= len(schedule) or t != schedule[i]) for i, t in enumerate(exam["types"])):
        return "schedule"
    for key in ("score", "block", "stamina", "max_stamina", "playable", "plays"):
        if obs["num"][key] != view["turn_play_count" if key == "plays" else key]:
            return key
    for zone in _ZONES:
        native = [_face(solver, c) for c in getattr(session.deck, zone)]
        shown = [(c["id"], c.get("u", 0), tuple(map(tuple, c.get("c", ()))), tuple(c.get("g", ()))) for c in obs[zone]]
        matches = native == shown if zone == "hand" else Counter(native) == Counter(shown)
        if not matches:
            return zone
    if list(session.drinks) != obs["drinks"]:
        return "drinks"
    if set(map(tuple, obs["legal"])) != set(session.legal_actions()):
        return "legal"
    return None


def compare_hif(request, result, *, selections=None):
    """Reopen and replay using the friend's runtime, only on an audited candidate.

    selections[step] lists the order and chosen card numbers *in 77's own
    menu*. GE indices cannot be presumed to be indices in that menu. The
    caller must resolve both using the same actual receipt. No private board
    or inferred key is returned. Success is not proof of every status or grant.
    """
    if (
        request["mode"] != "verify"
        or request["initial"]["exam"]["produce"] not in ("produce-007", "produce-008")
        or not request.get("binding")
        or request["binding"] != result.get("binding")
        or result.get("status") != "verified"
        or result.get("scope") != "wire_replay"
        or result.get("public_gauge_repaired")
        or not result.get("candidate")
    ):
        return {"compared": False}
    from GakumasCLI.tools import hif_seed_solve as solver
    from GakumasCLI.scenario.hif_live import apply_prefix

    key = result["candidate"]
    opened = solver.opening(request["loadout"], key["seed"])
    s = opened["session"]
    issue = "opening_offset" if opened["k"] != key["burn"] else _mismatch(solver, s, request["initial"])
    checked = 0
    for i, event in enumerate(request["events"]):
        if issue:
            break
        action, *prompts = event["actions"]
        menus = (selections or {}).get(i, ())
        if len(menus) != len(prompts):
            issue = "selection_count"
            break
        commands = []
        for menu, (_, requested) in zip(menus, prompts, strict=True):
            order, picks = menu["candidate_numbers"], menu["picked_numbers"]
            if len(picks) != len(requested) or len(set(picks)) != len(picks) or any(order.count(n) != 1 for n in picks):
                issue = "selection_binding"
                break
            commands.append(("select", [order.index(n) for n in picks]))
        if issue:
            break
        if tuple(action) not in s.legal_actions():
            issue = "action"
            break
        previous = len(s.deck.select_choices)
        apply_prefix(s, [*commands, action])
        if s.state.select_index_queue or len(s.deck.select_choices) != previous:
            # An unconsumed pick or a choice supplied by the friend's heuristic
            # would turn a receipt comparison into another policy rollout.
            issue = "selection_not_replayed"
            break
        issue = _mismatch(solver, s, event["after"])
        if not issue:
            checked += 1
    return {"compared": True, "steps": checked, "scope": "visible_subset", "difference": issue}
