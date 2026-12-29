"""Bind a recorded Tower step to the existing Maa host, without replaying coordinates."""

from uuid import uuid4
from contextlib import contextmanager

from .hand import hand_changed
from .choices import covers_point
from .receipts import tap_intent, checked_job, acknowledge_tap, verify_choice_confirmation


def route_change(source, screen, frame=None, *, bound_slot=None):
    """Compare observed facts. An animated status icon is not a numerical change."""
    before, now = source.observation, screen.observation
    for field in ("turns", "attribute", "score", "stamina", "genki", "drinks"):
        if getattr(before, field) != getattr(now, field):
            return field
    known = dict(before.statuses)
    if bound_slot is not None:  # Binding a physical target, not advancing a route.
        if (hand_changed(before.hand, now.hand) or not 0 <= bound_slot < len(now.hand)
                or now.hand[bound_slot] is None or bound_slot not in now.playable):
            return "hand"
    else:
        for field in ("hand", "playable", "available_drinks"):
            if getattr(before, field) != getattr(now, field):
                return field
    if frame is not None:
        if not now.end_available or now.rejected_score is not None:
            return "unverified"
        known.setdefault("good_impression_turns", frame.review)
        known.setdefault("motivation", frame.aggressive)
    return next((name for name, value in now.statuses if name in known and known[name] != value), None)


class ReplayInputs:
    """Only the in-flight step is attached to the profile's existing checkpoint."""

    def __init__(self, battle, check):
        self.battle = battle
        self.check = check
        self.owner = uuid4().hex
        self.pending = {}
        self.persist = None

    def bind(self, state, persist):
        self.pending = state.setdefault("pending", {})
        self.persist = persist

    def save(self):
        if self.persist is not None:
            self.persist()

    def require_submission(self):
        if "job" in self.pending and self.pending["job"] is None:
            raise ValueError("只有目标意图，缺少实际出牌回执")

    def _verify_fixed_slot(self, point, purpose):
        """Recheck the actual source on each tap, without requiring every neighbour."""
        pending, battle = self.pending, self.battle
        slot = pending["fixed_slot"]
        target = pending.get("physical_card")
        if target is None or target["source_slot"] != slot:
            raise ValueError("同名异定制，无法确认原槽位")
        confirming = purpose == "confirm-card"
        if confirming:
            if not any(t["purpose"] in ("select-card", "retry-select-card") and t["run"] == self.owner
                       for t in pending.get("taps", ())):
                raise ValueError("同名异定制，缺少原槽位选中回执")
        elif purpose not in ("select-card", "retry-select-card"):
            return
        image = getattr(battle, "image", None)
        # SELECT proves the column only. A previously selected copy can have
        # moved between taps. A raised row must not enter the live-hand cache.
        fresh = None
        if image is not None:
            if (confirming and hasattr(battle, "read_recorded_preview")
                    and any(battle._hif_card_is_raised(b) for b in battle.hand_boxes(image)[0])):
                fresh = battle.read_recorded_preview(image, slot)
            else:
                fresh = battle.observe_live(image, bound_slot=slot)
        if (fresh is None or fresh.observation.frame_id != battle.frame_id
                or fresh.observation.frame_id == pending["frame"] or slot >= len(fresh.boxes)
                or route_change(battle.live_screen, fresh, bound_slot=slot)):
            raise ValueError("同名异定制，实时手牌或原槽位无法核实")
        if not covers_point(fresh.boxes[slot], point):
            raise ValueError("同名异定制，目标点与原槽位不符")

    def tap(self, phase, point, purpose, *, dispatch=None, revalidate=None, prepare=None):
        self.check()
        pending = self.pending
        if pending.get("sending"):
            raise ValueError("上一笔输入回执未知，未重复派发")
        issue = dispatch if dispatch is not None else self.battle.click

        def begin():
            if phase == "primary" and "fixed_slot" in pending:
                self._verify_fixed_slot(point, purpose)
            # The active guard can replace the image. Both the panel step
            # and the input journal must reference the frame actually used.
            if prepare is not None:
                prepare()
            pending["sending"] = tap_intent(phase=phase, frame=self.battle.frame_id, point=point,
                                            purpose=purpose, run=self.owner)
            self.save()

        if getattr(issue, "replay_guard", False) is True:
            result = issue(point, purpose=purpose, revalidate=revalidate, prepare=begin)
        else:
            begin()
            result = issue(point, purpose=purpose)
        prior = pending.setdefault("taps", [])
        intent = pending["sending"]
        receipt = acknowledge_tap(intent, result, previous=prior)
        prior.append(receipt)
        del pending["sending"]
        # A stop immediately after dispatch must not erase the actual job.
        self.save()
        return receipt["job"]

    @contextmanager
    def observe(self, phase):
        """Observe this instance's original guarded clicks, including nested dialog guards."""
        host = self.battle
        dispatch = host.click
        start = len(self.pending.get("taps", ()))

        def click(point, *, purpose, revalidate=None, prepare=None):
            return self.tap(phase, point, purpose, dispatch=dispatch, revalidate=revalidate, prepare=prepare)

        click.replay_guard = getattr(dispatch, "replay_guard", False) is True
        overrides = {"click": click}
        if phase == "primary" and hasattr(host, "current_card_target"):
            locate = host.current_card_target

            def current_card_target(image, first, slot):
                bound = locate(image, first, slot)
                if bound is not None:
                    screen, actual, box = bound
                    card = screen.observation.hand[actual]
                    if card != first.observation.hand[slot]:
                        raise ValueError("出牌目标与重新定位的实牌不符")
                    self.pending["physical_card"] = dict(frame=host.frame_id, source_slot=actual, card_id=card,
                                                         box=list(map(int, box)))
                return bound

            overrides["current_card_target"] = current_card_target
        if phase == "choice":
            overrides.update(pending_record={"pending": self.pending}, position_owner=self.owner,
                             write_pending_record=self.save)
        original = {key: vars(host)[key] for key in overrides if key in vars(host)}
        vars(host).update(overrides)
        try:
            yield start
        finally:
            for key in overrides.keys() - original.keys():
                vars(host).pop(key, None)
            vars(host).update(original)

    def completed(self, start, purpose, result):
        """Normal Maa helpers return None after their final, individually checked tap."""
        taps = self.pending.get("taps", ())[start:]
        if not taps:
            return checked_job(result)
        job = checked_job(taps[-1]["job"])
        if taps[-1]["purpose"] != purpose or (result is not None and checked_job(result) != job):
            raise ValueError("实际派发回执与预期动作不符")
        return job

    def retry_receipt(self, rebuild, result):
        """The same-formation option and the final OK are different inputs."""
        job = self.completed(0, "retry-confirm", result)
        taps = self.pending.get("taps", ())
        option = "retry-rebuild-formation" if rebuild else "retry-same-formation"
        if taps and (len(taps) < 2 or taps[-2]["purpose"] != option or checked_job(taps[-2]["job"]) == job):
            raise ValueError("再挑战选项与确认回执不符")
        return job

    def restore_choice(self):
        """Finish a torn write only from the matching physical receipt, never by tapping."""
        if self.pending.get("sending"):
            raise ValueError("上次选择的派发回执未知，未重复派发")
        progress = self.pending.get("choice_progress", {})
        steps = list(progress.get("steps", {}).values())
        limit = self.pending.get("move_limit", {})
        if "job" in limit:
            steps.append(limit)
        for step in steps:
            # A completed step has a unique job. Until that write lands,
            # the original dispatch frame and point are our only binding.
            job = checked_job(step["job"]) if step.get("job") is not None else None
            matches = [tap for tap in self.pending.get("taps", ())
                       if tap["phase"] == "choice" and tap["run"] == step.get("owner")
                       and tap["purpose"] == step.get("purpose", "confirm-move-limit")
                       and (tap["job"] == job if job is not None else
                            tap["frame"] == step.get("frame") and tap["point"] == list(step.get("point", ())))]
            if len(matches) != 1:
                raise ValueError("选牌回执缺失或冲突，未重复派发")
            tap = matches[0]
            point = step.get("point", tap["point"])
            if list(point) != tap["point"] and not all(covers_point(step.get("box"), p)
                                                      for p in (point, tap["point"])):
                raise ValueError("选牌回执冲突，未重复派发")
            if job is None:
                step["job"] = checked_job(tap["job"])
                self.save()


def card_identity(identity):
    """Opening and generated unedited cards differ only in the empty growth encoding."""
    if len(identity) == 5 and identity[2:4] == (0, None):
        return (*identity[:3], "[]", identity[4])
    return identity


def check_choice_receipt(receipt, menu, selection, pending):
    """The requested engine identity and the physical cell have separate evidence."""
    slots = [slot for slot, _ in receipt.slots]
    if (receipt.effect != menu.effect or not receipt.frame_id
            or tuple(guid for _, guid in receipt.slots) != selection.targets
            or len(set(slots)) != len(slots)
            or any(type(slot) is not int or not 0 <= slot < len(menu.cards) for slot in slots)):
        raise ValueError("选择回执与预期不符")
    job = checked_job(receipt.job_id)
    if not pending.get("choice_progress") or not any(
            t["phase"] == "choice" and t["job"] == job and t["run"] == receipt.owner
            for t in pending.get("taps", ())):
        raise ValueError("选择回执与实际派发不符")
    verify_choice_confirmation(menu, pending["choice_progress"], receipt)
