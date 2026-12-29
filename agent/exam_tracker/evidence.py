"""Public evidence shared by the offline test harness and the optional Maa observer."""

from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from typing import Literal
from pathlib import Path
from dataclasses import asdict, dataclass

_ZONES = ("hand", "deck", "grave", "lost", "hold")
_HIF = {
    "qualify-1": ("produce-007", "mid1"),
    "qualify-2": ("produce-007", "mid2"),
    "qualify-3": ("produce-007", "final"),
    "r1": ("produce-008", "mid1"),
    "r2": ("produce-008", "final"),
}


class ScheduleMismatch(ValueError):
    """The observed timeline does not belong to the proposed turn pool."""


@dataclass(frozen=True)
class Exam:
    """One exam attempt, including retries of an otherwise identical stage."""

    run: str
    stage: str
    attempt: str
    profile: Literal["tower", "hif"]


def tower_loadout(engine) -> dict:
    """Retain the verified custom branch for each ordered TowerEngine instance."""
    result = deepcopy(engine.setup)
    cards = engine.document["produce_cards"]
    for src, card in zip(cards, result["opening"]["deck"], strict=True):
        if (src["id"], src["upgrade_count"]) != (card["id"], card["upgradeCount"]):
            raise ValueError("tower loadout order changed")
        parts = [[c["id"], c["customize_count"]] for c in src.get("customizes", ())]
        if sum(level for _, level in parts) != card["customizeCount"]:
            raise ValueError("tower customization mismatch")
        card["_benchCustomizes"] = parts
    return result


def hif_pool(solver, loadout: dict) -> dict:
    """Use the packaged rule-77 schedule calculation on a *supplied* ordered deck.

    Its two neutral controls check determinism of the representation, not
    whether the host really knew the pre-shuffle order of a particular attempt.
    """
    expected = [(c["produce_card_id"], c["current_upgrade_count"]) for c in loadout["deck_cards"]]
    opening, _ = solver.prepare(loadout)
    if opening != expected:
        raise ValueError("77 expands or changes the supplied deck")
    session = solver.opening(loadout, 1)["session"]
    pool, mutable = solver.turn_pool(session)
    values = session.deck.audition_parameter_values
    order = sorted(values, key=values.get, reverse=True)
    if len(pool) != mutable or sorted(order) != [1, 2, 3]:
        raise ValueError("unsupported audition pool")
    return {"order": order, "counts": [pool.count(key) for key in order]}


def action_tokens(bindings, executed, choices=(), *, owner=None):
    """Resolve from NativeTowerSession.actions before it is replaced by the new legal set.

    Each pick pairs the physical ChoiceReceipt with ordered *engine* menu instance
    IDs, not a list of OCR titles, hand indices or screen positions.
    """
    matches = [key for key, value in bindings.items() if value == executed]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous physical action")
    actions = [list(matches[0])]
    used = set()
    for menu_ids, receipt in choices:
        if not owner or receipt.owner != owner or not receipt.frame_id or not receipt.effect:
            raise ValueError("unbound choice receipt")
        if type(receipt.job_id) is not int or receipt.job_id <= 0 or receipt.job_id in used:
            raise ValueError("missing or repeated choice job")
        used.add(receipt.job_id)
        menu = tuple(menu_ids)
        ids = [guid for _, guid in receipt.slots]
        if len({slot for slot, _ in receipt.slots}) != len(ids):
            raise ValueError("duplicate physical choice slot")
        if len(set(ids)) != len(ids) or any(not guid or menu.count(guid) != 1 for guid in ids):
            raise ValueError("unbound choice instance")
        actions.append(["select", [menu.index(guid) for guid in ids]])
    return actions


def observed_types(turns: int, *, panel=(), observed=()) -> tuple[int | None, ...]:
    """Only measured attributes from Hiro's panel and the actual turn-by-turn prefix."""
    if type(turns) is not int or turns < 1:
        raise ValueError("invalid base turn count")
    result = [None] * turns
    for source in (panel, observed):
        for i, attr in enumerate(source):
            if attr is None or attr == "":
                continue
            code = {"Vo": 1, "Da": 2, "Vi": 3}.get(attr, attr)
            if type(code) is not int or code not in (1, 2, 3):
                raise ValueError("unknown turn type")
            slot = min(i, turns - 1)
            if i >= turns and result[slot] is None:
                raise ValueError("extra turn cannot establish the final scheduled turn")
            if result[slot] not in (None, code):
                raise ValueError("conflicting measured turn types")
            result[slot] = code
    return tuple(result)


def public_card(card):
    return {k: deepcopy(card[k]) for k in ("id", "u", "c", "g") if k in card}


def face_key(card):
    return json.dumps(card, sort_keys=True)


def _public(frame):
    # Keep only the documented UIObs fields. A sorted pile is never an
    # unshuffled loadout. The ordering of hands and bottles is significant.
    keys = ("v", "num", "stance", "status", "drinks", "legal", "ench", "timers", "costs", "pcount")
    obs = {key: deepcopy(frame[key]) for key in keys if key in frame}
    obs["exam"] = {key: deepcopy(frame["exam"][key]) for key in ("idol", "produce", "step", "plan", "turn", "limit", "permil")}
    # A mixed UIObs timeline can include predictions even at a missing
    # earlier position. Request() replaces it from the independent evidence.
    obs["exam"]["types"] = [None] * obs["exam"]["limit"]
    if "select" in frame:
        raise ValueError("selection not settled")
    for zone in _ZONES:
        cards = [public_card(card) for card in frame[zone]]
        if zone != "hand":
            cards.sort(key=face_key)
        obs[zone] = cards
    return obs


class Replay:
    """Immutable captures in, observations and committed commands out.

    Call committed only after DecisionBox.observe_transition has accepted the
    complete effect. The original recovery checkpoint remains the host's owner.
    """

    def __init__(self, exam: Exam, initial: dict):
        self.exam = exam
        self._initial = _public(initial)
        self._events = {}
        self._closed = False

    def snapshot(self):
        """Share immutable, already-scrubbed rows. Only the worker materializes the full wire copy."""
        from copy import copy

        snapshot = copy(self)
        snapshot._events = self._events.copy()
        return snapshot

    def refresh(self, frame: dict) -> bool:
        """Replace the current position only when its public evidence changed."""
        if self._closed:
            raise ValueError("exam already finished")
        view = _public(frame)
        if any(view["exam"][k] != self._initial["exam"][k] for k in ("produce", "idol", "plan", "step", "permil")):
            raise ValueError("different exam or multipliers")
        if not self._events:
            if self._initial == view:
                return False
            self._initial = view
        else:
            last = next(reversed(self._events))
            if self._events[last]["after"] == view:
                return False
            self._events[last] = dict(self._events[last], after=view)
        return True

    def committed(self, exam: Exam, receipt: tuple[str, int], actions: list, after: dict):
        if not self.exam.run or not self.exam.attempt or exam != self.exam:
            raise ValueError("different or unknown exam attempt")
        owner, job = receipt
        if not owner or type(job) is not int or job <= 0 or not actions:
            raise ValueError("missing completed job")
        closing = "result_score" in after
        if closing:
            if set(after) != {"result_score"} or type(after["result_score"]) is not int or after["result_score"] < 0:
                raise ValueError("invalid result")
            frame = after.copy()
        else:
            frame = _public(after)
            if any(frame["exam"][key] != self._initial["exam"][key] for key in ("produce", "idol", "plan", "step", "permil")):
                raise ValueError("different exam or multipliers")
        event = {"actions": deepcopy(actions), "after": frame}
        if receipt in self._events:
            if self._events[receipt] != event:
                raise ValueError("conflicting receipt")
            return
        if self._closed:
            raise ValueError("exam already finished")
        self._events[receipt] = event
        self._closed = closing

    def request(self, *, measured=(), ordered_loadout: dict | None = None, pool: dict | None = None) -> dict:
        """A public projection cannot implicitly promote itself to a verified opening."""
        result = deepcopy(dict(mode="observe", loadout={}, initial=self._initial, events=list(self._events.values())))
        # Keep the local attempt and ordered job IDs for the optional 77 replay.
        # None of these identifiers are inputs to the engine.
        result["binding"] = {**asdict(self.exam), "receipts": [list(job) for job in self._events]}
        initial = result["initial"]["exam"]
        n = initial["limit"]
        measured = observed_types(n, observed=measured)
        frames = [result["initial"], *(e["after"] for e in result["events"] if "exam" in e["after"])]
        for frame in frames:
            frame["exam"]["types"] = list(measured)
        if ordered_loadout is None or not self.exam.run or not self.exam.attempt or not self.exam.stage:
            return result
        through = max(frame["exam"]["turn"] for frame in frames)
        if initial["turn"] != 1 or None in measured[:through]:
            return result
        if any(k in ordered_loadout for k in ("seed", "randomState", "rng", "burn")):
            raise ValueError("opening cannot include the answer")
        if self.exam.profile == "hif":
            produce, step = _HIF[self.exam.stage]
            if (ordered_loadout["produce_id"], ordered_loadout["round"]) != (produce, step):
                raise ValueError("HIF stage mismatch")
        elif self.exam.profile == "tower":
            opening = ordered_loadout["opening"]
            if any(k in opening for k in ("randomState", "seed", "turnTargets", "turnPermils")):
                raise ValueError("tower opening must precede the draw")
            if any(c.get("customizeCount") and not c.get("_benchCustomizes") for c in opening["deck"]):
                raise ValueError("tower customizations need their branch identities")
            pool = {key: ordered_loadout[key] for key in ("order", "counts")}
        else:
            raise ValueError("unsupported profile")
        if pool is not None:
            order, counts = pool["order"], pool["counts"]
            if (
                sorted(order) != [1, 2, 3]
                or len(counts) != 3
                or sum(counts) != n - 3
                or any(type(c) is not int or c < measured[:-3].count(i) for i, c in zip(order, counts))
                or any(value not in (None, i) for value, i in zip(measured[-3:], reversed(order)))
            ):
                raise ScheduleMismatch("schedule disagrees with the bound stage")
            result["pool"] = deepcopy(pool)
        elif None in measured:
            return result
        result.update(mode="verify", loadout=deepcopy(ordered_loadout))
        return result


def track(binary: Path, master: Path, request: dict, *, worker=False, runner=None) -> dict:
    """Return private diagnostics only. The response is never fed to V3."""
    wire = {k: request[k] for k in ("mode", "loadout", "initial", "events", "pool") if k in request}
    data = json.dumps(wire, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    options = {}
    if worker:
        import os

        options.update(
            env=dict(os.environ, RAYON_NUM_THREADS="2"),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
            stderr=subprocess.DEVNULL,
        )
    run = (runner or subprocess.run)([str(binary), str(master)], input=data, stdout=subprocess.PIPE, check=True, **options)
    result = json.loads(run.stdout)
    if "candidate" in result:
        result["binding"] = deepcopy(request["binding"])
    return result
