"""Copy only settled, public Maa evidence. No controller or strategy callbacks."""

from __future__ import annotations

import re
import json
from uuid import uuid4
from dataclasses import asdict, replace
from collections.abc import Iterator

from agent.live_decision.live_core.rules import native_drink_ids, ordered_drink_slots
from agent.live_decision.live_core.events import job_id

from .worker import Prefix, submit, release
from .evidence import Exam, Replay, face_key, public_card, action_tokens, observed_types


def _instance_evidence(raw, rules):
    """Join each public face to its instance *before* canonicalizing piles."""
    from agent.live_decision.high_score.chinai77_battle import _zone_cards

    zones, modifiers = {}, {}
    for name in ("hand", "deck", "grave", "lost", "hold"):
        pairs = _zone_cards(raw, rules, name)
        # Equal off-hand faces must not retain the simulator's draw order.
        if name != "hand":
            pairs.sort(key=lambda p: (face_key(public_card(p[1])), p[0]["guid"]))
        zones[name] = [row["guid"] for row, _ in pairs]
        for row, _ in pairs:
            if row["tmp_upgrade"] or row["support_upgrades"]:
                modifiers[row["guid"]] = dict(tmp=row["tmp_upgrade"], supports=list(row["support_upgrades"]))
    return dict(zones=zones, modifiers=modifiers)


def _view(native, request, hud, bindings, panel, *, bottles=None):
    """Use the same V2 encoder even when the policy itself is a V1 model."""
    from agent.live_decision.idol_road_native import native_v2
    from agent.live_decision.high_score.chinai77_opening import opening_frame
    from agent.live_decision.high_score.gkms_master_forms import PLAN_CODES

    rules = native.rules
    raw = json.loads(native.native.export_json())

    def customize_ids(identifier, grade):
        return rules.master.card(identifier, grade).get("produceCardCustomizeIds") or ()

    view = native_v2(rules.uiobs, raw, native.exam, tuple(bindings), customize_ids=customize_ids)
    exam = view["exam"]
    # The policy's hypothetical schedule must never reach the scanner.
    exam["types"] = []
    if exam["produce"] == "tower":
        exam["plan"] = PLAN_CODES[request.plan_type.value] - 1
    view = opening_frame(view, exam["limit"])
    hand = native.native.zone("hand")
    slots = dict(request.card_slots)
    proof = dict(id=hud.frame_id, hand_slots=[slots[uid] for uid in hand])
    if exam["produce"] != "tower":
        proof.update(_instance_evidence(raw, rules))
        for name in ("deck", "grave", "lost", "hold"):
            view[name].sort(key=lambda card: face_key(public_card(card)))
    observed = []
    if hud.turns == exam["limit"] - exam["turn"] + 1:
        observed.append("turn")
    if tuple((panel.get("permil") or {}).get(k) for k in ("Vo", "Da", "Vi")) == tuple(exam["permil"]):
        observed.append("permil")
    ids = {card.instance_id: card.card_id for card in request.state.deck.hand}
    if not hud.estimated_upgrade_slots and len(hand) == len(hud.hand) and all(ids[uid] == hud.hand[slots[uid]] for uid in hand):
        observed.append("hand")
    # A native token indexes occupied bottles in physical order. A retained
    # bottle from an earlier read does not prove any currently empty slots.
    drinks = ordered_drink_slots(request.drink_slots)
    if (
        bottles is not None
        and getattr(bottles, "fully_observed", True) is True
        and all(row.get("state", "OCCUPIED") == "OCCUPIED" for row in bottles.values())
        and drinks == ordered_drink_slots(hud.drinks)
        and dict(drinks) == {slot: row.get("drink_id") for slot, row in bottles.items()}
        and native_drink_ids(rules.drink_forms, drinks) == list(view["drinks"])
    ):
        proof["drink_slots"] = [slot for slot, _ in drinks]
        observed.append("drinks")
    # Screen readings outrank the simulated values. A rejected score and
    # modeled play counts are not independent observations of the full num.
    for key, field in (("score", "score"), ("stamina", "stamina"), ("block", "genki")):
        value = getattr(hud, field)
        if type(value) is int and (key != "score" or hud.rejected_score is None):
            view["num"][key] = value
    proof["observed"] = observed
    return view, proof


class Observer:
    """One attempt. Never reuse a previous retry's deck, jobs or predictions."""

    def __init__(self, host, native, label, session, *, resumed=False):
        profile = "tower" if native.exam["produce"] == "tower" else "hif"
        local = uuid4().hex
        owner = getattr(host, "position_owner", None) or getattr(getattr(session, "trace", None), "produce_run_id", None)
        stage = str(host.loadout.overview.layer) if profile == "tower" else label
        self.exam = Exam(owner or local, stage, local, profile)
        self.host, self.native = host, native
        self.session = session
        self.label = label
        self.scope = self._scope()
        self.closed = False
        self.resumed = resumed or getattr(native, "from_checkpoint", False)
        self.panel = getattr(host, "opening_panel", None) or {}
        self.measured = []
        self.opening = {}
        self.replay = None
        self.actions, self.frames, self.selections = [], [], {}
        self.sent_job = self.accepted_step = None
        self.choices = []
        self.committed_jobs = set()
        self.failed = None
        self.outstanding = None
        self.progress = None

    def _scope(self):
        """Use only identities the host already holds. Never visit a profile."""
        host = self.host
        trace = getattr(self.session, "trace", None)
        stage = str(host.loadout.overview.layer) if self.exam.profile == "tower" else getattr(host, "label", None)
        return (
            id(getattr(host, "native_session", None)), id(trace),
            getattr(host, "position_owner", None), getattr(trace, "produce_run_id", None),
            getattr(host, "__dict__", {}).get("producer_id"), getattr(trace, "__dict__", {}).get("producer_id"),
            getattr(trace, "exam_retries", {}).get(self.label, 0),
            stage, *(self.native.exam.get(k) for k in ("produce", "step", "idol")),
        )

    def notice(self, name, *args):
        """Observer failures can invalidate only the diagnostic attempt."""
        if self.closed:
            return
        try:
            if self.scope != self._scope():
                self.failed = "scope_changed"
                self.closed = True
                self._expire()
                if self.progress is not None:
                    self.progress.finished = True
                return
            if self.failed and name != "finish":
                return
            if self.replay is None and name not in ("visible", "finish"):
                # A restored prompt predates this attempt's public evidence.
                self.resumed = True
                return
            getattr(self, name)(*args)
        except Exception as error:
            self.failed = f"{name}.{type(error).__name__}"
            self._report(getattr(args[0], "score", None) if name == "finish" else None)
        finally:
            if name == "finish" or self.closed:
                self.closed = True
                release(self.exam)

    def _expire(self):
        if self.outstanding is not None:
            self.outstanding.set()
            self.outstanding = None

    def _report(self, score=None):
        try:
            self._expire()
            prefix = Prefix(
                self.exam,
                None if self.failed or self.replay is None else self.replay.snapshot(),
                self.opening,
                tuple(self.measured),
                tuple(self.frames),
                tuple(self.actions),
                dict(self.selections),
                score,
                self.failed,
                progress=self.progress,
            )
            self.outstanding = prefix.expired
            submit(prefix)
        except Exception:
            # No diagnostic (including a failed diagnostic) can stop Maa.
            self.failed = "submit"

    def _capture(self, request, view, proof):
        if self.resumed or view["exam"]["turn"] != 1:
            return {"missing": ["opening_before_resume"]}
        if "drinks" not in proof["observed"]:
            return {"missing": ["opening_drinks_unread"]}
        try:
            if self.exam.profile == "tower":
                from .tower import capture

                return capture(self.host, self.native, request, view, self.exam.stage)
            from .hif import capture

            return capture(self.host, self.native, request, view, self.exam.stage, proof=proof)
        except Exception as error:
            reason = str(error)
            # Keep the narrow opening diagnostic, never arbitrary UI text.
            if not re.fullmatch(r"(?:hif|tower)_[a-z_]+", reason):
                reason = "opening." + type(error).__name__
            return {"missing": [reason]}

    def visible(self, request, legal):
        if isinstance(legal, Iterator):
            # An observer may not consume the strategy's single-use input.
            raise ValueError("one-shot legal iterator")
        screen = self.host.live_screen
        hud = screen.observation
        bindings = {k: action for k, action in self.native.actions.items() if action in legal}
        view, proof = _view(self.native, request, hud, bindings, self.panel, bottles=getattr(screen, "drinks", None))
        changed = True
        if self.replay is None:
            self.opening = self._capture(request, view, proof)
            self.replay = Replay(self.exam, view)
            self.measured = list(observed_types(view["exam"]["limit"], panel=self.panel.get("turn_types") or ()))
        elif self.accepted_step is not None:
            self._commit(view)
        else:
            # A reread or a cancelled first tap is not another play. Keep
            # the final before-frame for the *actual* physical dispatch.
            changed = self.replay.refresh(view)
            previous = self.frames.pop()
            changed = changed or previous != proof
        turn = view["exam"]["turn"]
        previous_types = self.measured
        self.measured = observed_types(
            len(self.measured), panel=self.measured, observed=[None] * (turn - 1) + [("vocal", "dance", "visual").index(hud.attribute) + 1]
        )
        self.frames.append(proof)
        self.request_id, self.bindings = request.snapshot_id, bindings
        self.hand = hud.hand
        self.drinks = tuple(zip(ordered_drink_slots(request.drink_slots), view["drinks"], strict=True))
        self.intent = None
        self.dispatch = None
        self.sent_job = None
        self.choices = []
        if changed or self.measured != previous_types or self.outstanding is None:
            self._report()

    def decision(self, request, action):
        if request.snapshot_id != self.request_id or action not in self.bindings.values():
            raise ValueError("unbound intent")
        self.intent = action

    def reread(self, request, released):
        if released and self.accepted_step is None and self.request_id == request.snapshot_id:
            self.intent = self.dispatch = self.sent_job = None
            self.choices = []

    def target(self, action, slot, screen):
        # current_card_target may have rebound a uniquely visible card
        # between deciding and clicking. Keep the original observation too.
        self.dispatch = (action, slot, screen.observation.hand, getattr(self.host, "frame_id", None))

    def _physical_play(self, action, row):
        row.update(source_slot=action.source_slot, instance_id=action.card_instance_id)
        if self.dispatch is None:
            return
        target, slot, seen, frame_id = self.dispatch
        if target != action or seen[slot] != self.hand[action.source_slot]:
            raise ValueError("different dispatched card")
        if frame_id is not None:
            row["dispatch_frame_id"] = frame_id
        if slot == action.source_slot:
            return
        row.update(source_slot=slot, requested_slot=action.source_slot)
        proof = self.frames[-1].copy()
        proof["requested_hand_slots"] = proof.pop("hand_slots")
        # No unique assignment for the other copies? Keep this confirmed
        # target but withhold the full slot map from the independent replay.
        if len(set(seen)) == len(seen) and set(seen) == set(self.hand):
            proof["hand_slots"] = [seen.index(self.hand[i]) for i in proof["requested_hand_slots"]]
        self.frames[-1] = proof

    def sent(self, request, action, job):
        self._expire()
        self.sent_job = None
        if (action is None or self.request_id != request.snapshot_id
                or self.intent is not None and self.intent != action):
            return
        if (number := job_id(job)) is not None:
            self.sent_job = (action, number)

    def choice(self, menu, receipt):
        if self.exam.profile == "tower" and receipt.owner is None:
            # Ordinary Tower scopes the completed menu to this in-memory
            # session. Don't mutate the original or transfer to a retry.
            receipt = replace(receipt, owner=self.exam.run)
        self.choices.append((tuple(c.instance_id for c in menu.cards), receipt))

    def accepted(self, request, action):
        if self.request_id != request.snapshot_id or self.accepted_step is not None or self.sent_job is None or self.sent_job[0] != action:
            raise ValueError("unpaired receipt")
        job = self.sent_job[1]
        owner = self.exam.run
        tokens = action_tokens(self.bindings, action, self.choices, owner=owner)
        jobs = [job, *(receipt.job_id for _, receipt in self.choices)]
        if len(set(jobs)) != len(jobs) or self.committed_jobs.intersection(jobs):
            raise ValueError("reused job")
        token = tokens[0]
        row = dict(owner=owner, job_id=job, frame_id=self.frames[-1]["id"], kind=token[0])
        if token[0] == "play":
            self._physical_play(action, row)
        elif token[0] == "drink":
            wire = self.native.rules.drink_forms[action.drink_id]
            if self.drinks[token[1]] != ((action.source_slot, action.drink_id), wire):
                raise ValueError("different dispatched bottle")
            row.update(source_slot=action.source_slot, drink_id=wire)
        self.committed_jobs.update(jobs)
        if self.choices:
            self.selections[len(self.actions)] = [dict(engine_instances=list(ids), receipt=asdict(receipt)) for ids, receipt in self.choices]
        self.accepted_step = ((owner, job), tokens, row)
        self.sent_job = None

    def _commit(self, after):
        receipt, tokens, row = self.accepted_step
        self.replay.committed(self.exam, receipt, tokens, after)
        self.actions.append(row)
        self.accepted_step = None

    def finish(self, settlement):
        self._expire()
        if self.progress is not None:
            self.progress.finished = True
        if settlement is None or settlement.score is None:
            return
        if not self.failed:
            if self.accepted_step is None:
                # The host can settle an idle strategy from a result page.
                # Record the real score without claiming an unseen final job.
                self.failed = "result_without_action"
            else:
                self._commit({"result_score": settlement.score})
        self._report(settlement.score)
