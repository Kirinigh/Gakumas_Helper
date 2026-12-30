"""Translate verified exam actions into fresh Maa input, with no coordinate replay."""

import time
from collections import Counter
from dataclasses import asdict, replace, dataclass

from agent.live_decision.exam_hud import battle_choice_buttons
from agent.live_decision.exam_loop import EXAM_CHANGE_TIMEOUT, ExamNoProgress, ExamReobserved
from agent.live_decision.idol_road_maa import TowerScreen, RecordedCardConfirmation, _center
from agent.live_decision.hif_card_retry import read_exam_select_markers, recheck_persistent_select
from agent.live_decision.live_core.rules import NativeChoice, ChoiceReceipt
from agent.live_decision.hif_choice_panel import hif_choice_grid, _choice_selected_slot
from agent.live_decision.idol_road_choice import confirm_move_limit, execute_native_choice, following_choice_visible
from agent.live_decision.live_core.replay import ReplayInputs, route_change, card_identity, check_choice_receipt
from agent.live_decision.live_core.timing import SLOW_DIALOG, SELECT_GRACE, dismissal_due
from agent.live_decision.live_core.actions import bound_marker
from agent.live_decision.live_core.choices import NATIVE_PANELS, NATIVE_HEADINGS, equivalent_instances
from agent.live_decision.live_core.choices import covers_point as _contains
from agent.live_decision.live_core.dialogs import battle_dialog_header
from agent.live_decision.live_core.session import TargetChanged
from agent.live_decision.live_core.receipts import drink_consumed
from agent.live_decision.high_score.contracts import CardRef, ActionKind, GameAction

from .setup import official_cards
from .engine import Face, Frame
from .seedlock import visible_grades

ATTRS = {"vocal": "Vo", "dance": "Da", "visual": "Vi"}
# Pinned Hiro's DMM preset for _settle_fast. During an active skill's score
# animation the next hand and SKIP button can already look actionable.
SCORE_SETTLE_SECONDS = 1.5


def _played_card_floating(image):
    from agent.production.vision import hand_slots as vision_hand_slots

    if getattr(image, "shape", ()) != (1280, 720, 3):
        return False
    return vision_hand_slots.played_card_floating(image)


@dataclass(frozen=True)
class _SampleReady:
    screen: TowerScreen
    frame_id: str
    point: tuple[int, int]


@dataclass
class _RouteSkip:
    """One acknowledged tap, valid only while observing that dispatch."""
    source: TowerScreen
    job: int
    last_frame: str
    frame: Frame
    sent_at: float
    reason: str = "waiting"

    def change(self, screen):
        return route_change(self.source, screen, self.frame)


@dataclass(frozen=True)
class _RouteSelection:
    tap: RecordedCardConfirmation
    source: TowerScreen
    frame: Frame
    slot: int


def _equivalent_copies(position, target):
    copies = [card_identity(position.hand[guid]) for guid, face in zip(
        position.frame.instances, position.frame.hand, strict=True) if face == target]
    return bool(copies) and len(set(copies)) == 1 and len(copies[0]) == 5


def choose_slot(expected, observed, slot, *, position=None, playable=None):
    """Keep the planned slot in order. Changing copies requires proven equivalence."""
    if type(slot) is not int or not 0 <= slot < len(expected) or Counter(expected) != Counter(observed):
        raise ValueError("手牌发生变化，无法唯一定位所选卡牌")
    if expected == observed:
        return slot
    target = expected[slot]
    candidates = [i for i, face in enumerate(observed) if face == target]
    if len(candidates) == 1:
        return candidates[0]
    if position is None:
        raise ValueError("手牌发生变化，无法唯一定位所选卡牌")
    if not _equivalent_copies(position, target):
        raise ValueError("同名异定制或效果不明，无法唯一定位所选卡牌")
    available = [i for i in candidates if playable is None or i in playable]
    return slot if slot in available else (available or candidates)[0]


class Playback:
    def __init__(self, battle, engine, check, report):
        self.battle = battle
        self.engine = engine
        self.check = check
        self.report = report
        self.faces = {}
        self.catalog = battle.native_rules
        for form, local_ids in self.catalog.cards.items():
            for card_id in local_ids:
                self.faces[card_id] = Face(*form)
        self.pending_action = None
        self.dialog_confirmed = False
        self._dismissal = None
        self._route_skip = None
        self._route_select = None
        self.inputs = ReplayInputs(battle, self._before_input)

    def _before_input(self):
        self._check_host()
        self.check()

    def _check_host(self):
        if (self.battle.algorithm != "recorded" or self.battle.native_session is not None
                or self.battle.guard_tower_controls is not True
                or getattr(self.battle.native_rules, "cards", None) != self.catalog.cards):
            raise ValueError("重放只允许在独立的偶像之路重放会话执行")

    def hand(self, screen):
        obs = screen.observation
        try:
            hand = tuple(self.faces[cid] for cid in obs.hand)
        except KeyError as exc:
            raise ValueError("当前手牌未绑定主表") from exc
        if len(hand) < 4:
            return hand
        inferred = visible_grades(self.engine.faces, hand)
        visible = screen.visible_titles | obs.explicit_upgrade_slots
        return tuple(face if slot in visible else inferred[slot] for slot, face in enumerate(hand))

    def _overlaps(self, image, screen, expected):
        # The card passed to Maa must be the same one compared to the route. Never
        # use the forecast to erase an explicit title or a confirmed upgrade.
        obs = screen.observation
        if len(obs.hand) < 4:
            return screen
        visible = screen.visible_titles | obs.explicit_upgrade_slots
        catalog = self.battle.native_rules.cards
        if len(expected) == 1 and Counter(self.faces.get(cid) for cid in obs.hand) != Counter(expected[0].hand):
            groups = [catalog.get(face, ()) for face in expected[0].hand]
            if len(groups) == len(obs.hand) and all(len(group) == 1 for group in groups):
                forms = Counter(group[0] for group in groups)
                corrected = self.battle.read_overlapping_forms(image, screen, forms).observation
                if len(corrected.hand) != len(obs.hand):
                    return screen
                bound = tuple(old if i in visible else new for i, (old, new) in enumerate(
                    zip(obs.hand, corrected.hand, strict=True)))
                confirmed = obs.explicit_upgrade_slots | (corrected.explicit_upgrade_slots - visible)
                changed = {i for i, cid in enumerate(bound) if cid != obs.hand[i]}
                obs = replace(obs, hand=bound, explicit_upgrade_slots=confirmed,
                              estimated_upgrade_slots=(obs.estimated_upgrade_slots | changed) - confirmed)
                screen = replace(screen, observation=obs)
        hand = list(obs.hand)
        estimated = set()
        for slot, face in enumerate(self.hand(screen)):
            if self.faces[hand[slot]] != face:
                ids = catalog.get(face, ())
                if len(ids) == 1:
                    hand[slot] = ids[0]
                    estimated.add(slot)
        if not estimated:
            return screen
        return replace(screen, observation=replace(
            obs, hand=tuple(hand), estimated_upgrade_slots=obs.estimated_upgrade_slots | estimated))

    def matches(self, screen, frame):
        observed = screen.observation
        return (observed.turns == frame.remaining and ATTRS[observed.attribute] == frame.attribute
                and observed.score == frame.score and observed.stamina == frame.stamina
                and observed.genki == frame.block and Counter(self.hand(screen)) == Counter(frame.hand))

    def _confirm(self, image, *, slow=False):
        response = self.battle.pending_dialog_button(image, self.pending_action, slow=slow)
        if not response or (self.pending_action is None and response[1] not in ("auxiliary", "detail-close")):
            self._dismissal = None
            return False
        if self._route_skip is not None:
            self._route_skip.reason = "dialog"
        self._route_skip = self._route_select = None
        box, phase = response
        point = _center(box)

        def same_dialog(fresh):
            current = self.battle.pending_dialog_button(fresh, self.pending_action, slow=slow)
            return current and current[1] == phase and _contains(current[0], point)

        if phase in ("auxiliary", "detail-close"):
            # Closing a cover never confirms or re-arms the recorded action.
            if self._dismissal and self._dismissal[0] == phase:
                _, old_point, sent, old_frame, previous = self._dismissal
                self._dismissal = phase, point, sent, self.battle.frame_id, image
                if (old_frame == self.battle.frame_id or not _contains(box, old_point)
                        or not dismissal_due(phase, point, previous, image, time.monotonic() - sent)):
                    return True
            purpose = "tower-cancel-dialog" if phase == "auxiliary" else "tower-close-detail"
            self.inputs.tap("auxiliary", point, purpose, revalidate=same_dialog)
            self._dismissal = phase, point, time.monotonic(), self.battle.frame_id, image
            return True
        self._dismissal = None
        if phase != "dialog-confirm" or self.dialog_confirmed:
            return False
        self.inputs.tap("dialog", point, "tower-confirm-action", revalidate=same_dialog)
        self.dialog_confirmed = True
        return True

    def _observe_skip(self, image, screen):
        tap = self._route_skip
        battle = self.battle
        prior = tap.source.observation
        if battle_choice_buttons(image) or battle_dialog_header(image) is not None:
            tap.reason = "dialog"
            self._route_skip = None
            return
        if screen is None:
            # During payouts the turn counter can advance before the hand
            # and score. That is enough to rule out a retry, never to advance.
            turns = battle.remaining_turns(image)
            if turns is not None and turns != prior.turns:
                self._route_skip = None
                tap.reason = "turns"
            else:
                tap.reason = "unread"
            return
        obs = screen.observation
        if changed := tap.change(screen):
            tap.reason = changed
            self._route_skip = None
            return
        if not obs.frame_id or obs.frame_id in (tap.last_frame, prior.frame_id) or obs.frame_id != battle.frame_id:
            tap.reason = "stale"
            return
        tap.last_frame = obs.frame_id
        if time.monotonic() - tap.sent_at < EXAM_CHANGE_TIMEOUT:
            return
        # Consume the allowance before any further input, even on a lost
        # receipt. Never reuse the original button coordinates.
        self._route_skip = None
        skip = battle.current_skip(image, prior.turns)
        if not skip or obs.frame_id != battle.frame_id:
            tap.reason = "control"
            return
        point = _center(skip)

        def same_skip(fresh):
            if not self._skip_at(fresh, prior.turns, point):
                return False
            current = battle.observe_live(fresh)
            return (current is not None and current.observation.frame_id == battle.frame_id != tap.last_frame
                    and tap.change(current) is None)

        self.inputs.tap("skip", point, "tower-route-skip-retry", revalidate=same_skip)
        tap.reason = "retried"

    def _observe_select(self, image):
        """Only a persistent, uniquely selected original card can need another confirmation."""
        pending = self._route_select
        tap = pending.tap
        battle = self.battle
        last = marker = None

        def marked(img, anchor):
            nonlocal marker
            if battle_choice_buttons(img) or battle_dialog_header(img) is not None:
                return False
            markers, _ = read_exam_select_markers(battle.context, img, read_strip=battle.read_hand_strip)
            centers = tuple(map(_center, markers))
            hit = bound_marker(centers, _center(anchor)[0], previous=marker)
            if hit is None:
                return False
            marker = marker or hit
            return True

        def selected(img, anchor):
            nonlocal last
            self.check()
            if (not battle.frame_id or battle.frame_id in (last, tap.frame_id, pending.source.observation.frame_id)
                    or not marked(img, anchor)):
                return None
            last = battle.frame_id
            preview = battle.read_recorded_preview(img, pending.slot)
            if (preview is None or preview.observation.frame_id != last or battle.frame_id != last
                    or route_change(pending.source, preview, pending.frame, bound_slot=pending.slot)):
                return None
            box = preview.boxes[pending.slot]
            if (abs(_center(box)[0] - _center(tap.box)[0]) <= 30
                    and abs(box[1] + box[3] - tap.box[1] - tap.box[3]) <= 30):
                return box
            return None

        if time.monotonic() - tap.sent_at < SELECT_GRACE:
            # A matching column alone does not identify the old turn or
            # its card. A contradiction disarms this optional confirmation.
            if selected(image, tap.box) is None:
                self._route_select = None
            return
        self._route_select = None
        box = recheck_persistent_select(image, tap.box, selected=selected, capture=battle.capture,
                                        stopping=lambda: battle.context.tasker.stopping)
        if box is None:
            return
        point = _center(box)

        def same_confirmation(fresh):
            current = selected(fresh, tap.box)
            return current is not None and _contains(current, point)

        self.inputs.tap("confirm-retry", point, "tower-route-confirm-retry", revalidate=same_confirmation)

    def _needs_score_settle(self, expected):
        """Distinguish the active skill's scoring animation from passive score ticks."""
        action = self.pending_action
        if action is None or action.kind != ActionKind.PLAY_CARD or len(expected) != 1:
            return False
        before = self.battle.live_screen.observation
        after = expected[0]
        if after.remaining != before.turns or after.score <= before.score or after.actions <= 0:
            return False
        face = self.faces[before.hand[action.source_slot]]
        return official_cards().get(face, {}).get("category") == "ProduceCardCategory_ActiveSkill"

    def wait(self, purpose, *, expected=(), remaining=None, settlement=False, feedback_from=None):
        """A remaining-turn request samples a deal. Route feedback uses expected frames."""
        self.inputs.require_submission()
        previous = None
        last = None
        sample_boxes = ()
        battle = self.battle
        action = self.inputs.pending.get("action", {})
        drink = action.get("source_slot") if action.get("kind") == ActionKind.USE_DRINK else None
        settle_score = not settlement and self._needs_score_settle(expected)
        route_skip = self._route_skip
        if self._route_select and (settlement or len(expected) != 1
                                   or self.matches(self._route_select.source, expected[0])):
            self._route_select = None
        if route_skip and not settlement:
            if len(expected) != 1 or expected[0].remaining == route_skip.source.observation.turns:
                route_skip = self._route_skip = None
        transitioning = False
        unread_since = None

        def inspect(image):
            nonlocal previous, last, transitioning, unread_since, sample_boxes
            self.check()
            now = time.monotonic()
            slow = unread_since is not None and now - unread_since >= SLOW_DIALOG
            if self._confirm(image, slow=slow):
                previous = None
                transitioning = True
                return None
            if settlement:
                result = battle.read_hiro_tower_settlement(image)
                if result:
                    unread_since = None
                    self._route_select = self._route_skip = None
                    return result if result.score is not None or result.failed else None
                if unread_since is None:
                    unread_since = now
                if self._route_skip is not None:
                    screen = battle.observe_live(image)
                    if screen is not None:
                        unread_since = None
                    self._observe_skip(image, screen)
                return None
            screen = (battle.observe_live(image, blocked_drink_slot=drink) if drink is not None
                      else battle.observe_live(image))
            if screen is not None:
                unread_since = None
            elif unread_since is None:
                unread_since = now
            if not screen and feedback_from is not None:
                # A real ranking can precede the model's final move. It also
                # disarms any SKIP retry while the player row is still loading.
                result = battle.read_hiro_tower_settlement(image)
                if result:
                    self._route_select = self._route_skip = None
                    return result if result.score is not None or result.failed else None
            if self._route_select:
                if screen is not None:
                    self._route_select = None
                else:
                    self._observe_select(image)
            if self._route_skip is not None:
                self._observe_skip(image, screen)
            if not screen:
                transitioning = True
                previous = None
                return None
            if route_skip:
                # A SKIP may already have restored stamina while the old
                # turn number, score and hand are still on the screen.
                transitioning = route_skip.change(screen) is not None
            if remaining is not None and (screen.skip is None or screen.observation.turns != remaining
                                          or not screen.observation.end_available):
                previous = None
                return None
            screen = self._overlaps(image, screen, expected)
            obs = screen.observation
            now = time.monotonic()
            key = (obs.turns, obs.attribute, obs.hand, obs.score, obs.stamina, obs.genki, obs.playable,
                   obs.drinks, obs.available_drinks)
            last = obs
            if feedback_from is not None:
                # A hidden engine instance or action counter cannot prove a
                # transition. A consumed drink has its own observable slot.
                if (drink is not None and drink in dict(obs.drinks)
                        and not drink_consumed(self.inputs.pending.get("drinks", ()), obs.drinks, drink)
                        or drink is None and self.matches(screen, feedback_from)):
                    previous = None
                    return None
            if expected and not any(self.matches(screen, frame) for frame in expected):
                previous = None
                return None
            if settle_score and (not obs.frame_id or _played_card_floating(image)):
                previous = None
                return None
            if (previous is None or previous[0] != key
                    or remaining is not None and not screen.same_hand_positions(sample_boxes)):
                previous = key, now, obs.frame_id, 1
                if remaining is not None:
                    sample_boxes = screen.boxes
                return None
            elapsed = now - previous[1]
            if settle_score:
                if obs.frame_id == previous[2]:
                    return None
                previous = key, previous[1], obs.frame_id, previous[3] + 1
                if elapsed < SCORE_SETTLE_SECONDS:
                    return None
                battle.log(dict(event="idol_road_route_score_settled", frame_id=obs.frame_id,
                                reads=previous[3], elapsed_ms=round(elapsed * 1000)))
            elif elapsed < .18:
                return None
            if remaining is not None:
                # SKIP can appear between the initial deal and an extra draw.
                # Reuse the pre-tap capture and the existing poll deadline, including on the lock turn.
                ready = self._sample_ready(screen)
                if ready is None:
                    previous = None
                return ready
            return screen

        def read(image):
            nonlocal previous, transitioning
            try:
                return inspect(image)
            except TargetChanged:
                # The guard withdrew this tap before journal creation. The
                # original action is still in flight; observe its successor.
                self._route_select = self._route_skip = previous = None
                transitioning = True
                if settlement or feedback_from is not None:
                    result = battle.read_hiro_tower_settlement(battle.image)
                    if result and (result.score is not None or result.failed):
                        return result
                return None

        # The first stable DMM hand can arrive after the entrance animation
        # and a cold load of the art/OCR models. Still require two reads.
        duration = 90 if battle.live_screen is None else 32
        if settlement:
            duration = 60
        def poll():
            try:
                return battle.poll(read, purpose, duration=duration)
            except ExamNoProgress:
                if not route_skip or not transitioning or settlement:
                    raise
                # Disarm the action. Only cancellation or detail-close can clear a late cover.
                self.check()
                self._route_skip = self._route_select = None
                self.pending_action = None
                return battle.poll(read, purpose, duration=EXAM_CHANGE_TIMEOUT)

        try:
            screen = poll()
        except ExamNoProgress as error:
            if route_skip:
                battle.log(dict(event="idol_road_route_skip_timeout", job_id=route_skip.job,
                                reason=route_skip.reason, frame_id=battle.frame_id))
            if last is not None:
                detail = "未取得连续一致的识别结果"
                if expected:
                    frame = expected[0]
                    detail = (f"预计剩余 {frame.remaining} 回合，{frame.score} 分，体力 {frame.stamina}，"
                              f"元气 {frame.block}，手牌 {[self.engine.name(card) for card in frame.hand]}")
                try:
                    cards = [self.engine.name(self.faces[cid]) for cid in last.hand]
                except KeyError:
                    cards = last.hand
                actual = (f"实读剩余 {last.turns} 回合，{last.score} 分，体力 {last.stamina}，"
                          f"元气 {last.genki}，手牌 {cards}")
                raise ValueError(f"{purpose} 已暂停，画面与预期不符。{detail}。{actual}") from error
            raise
        finally:
            self._route_skip = None
            self._route_select = None
        self.pending_action = None
        self._dismissal = None
        if isinstance(screen, _SampleReady):
            battle.live_screen = screen.screen
        elif hasattr(screen, "observation"):
            battle.live_screen = screen
        return screen

    def _sample_ready(self, screen):
        battle = self.battle
        if screen.observation.frame_id != battle.frame_id:
            return None
        fresh = battle.capture()
        skip = battle.current_skip(fresh, screen.observation.turns, sample=screen)
        if not skip or battle_choice_buttons(fresh) or battle_dialog_header(fresh) is not None:
            return None
        return _SampleReady(screen, battle.frame_id, _center(skip))

    def skip(self, sample):
        if sample.frame_id != self.battle.frame_id:
            raise TargetChanged("tower-sample-skip")
        self._before_input()
        self._send_skip(sample.screen.observation.turns, "tower-sample-skip", sample.point, sample=sample.screen)

    def _skip_at(self, image, remaining, point, *, sample=None):
        skip = (self.battle.current_skip(image, remaining, sample=sample) if sample is not None
                else self.battle.current_skip(image, remaining))
        return (skip and _contains(skip, point) and not battle_choice_buttons(image)
                and battle_dialog_header(image) is None)

    def skip_current(self, remaining, *, purpose):
        self._before_input()
        battle = self.battle
        fresh = battle.capture()
        skip = battle.current_skip(fresh, remaining)
        if not skip or battle_choice_buttons(fresh) or battle_dialog_header(fresh) is not None:
            raise TargetChanged(purpose)
        return self._send_skip(remaining, purpose, _center(skip))

    def _send_skip(self, remaining, purpose, point, *, sample=None):
        self.pending_action = GameAction(ActionKind.END_TURN)
        self.dialog_confirmed = False
        self._dismissal = None

        def bind_frame():
            # A late guard refresh may have replaced the original pre-tap frame.
            self.inputs.pending.update(action=asdict(self.pending_action), frame=self.battle.frame_id, remaining=remaining)

        return self.inputs.tap("skip", point, purpose, prepare=bind_frame,
                               revalidate=lambda image: self._skip_at(image, remaining, point, sample=sample))

    def _bind_menu(self, menu, selection, before):
        effect, effect_type, destination, minimum, maximum, options = menu
        targets = selection.targets
        if (not minimum <= len(targets) <= maximum or len(set(targets)) != len(targets)
                or getattr(selection, "effect", effect) != effect):
            raise ValueError("选择效果或目标数量与路线不符")
        cards = []
        identities = {}
        for guid, cid, level, _ in options:
            ids = self.catalog.cards.get((cid, level), ())
            if len(ids) != 1 or guid in identities:
                raise ValueError("选择面板卡牌无法映射")
            # A menu face does not encode growth, customizations or panic cost.
            # Unobserved candidates cannot prove interchangeability on their own.
            identity = before.hand.get(guid, ())
            identities[guid] = card_identity(identity) if len(identity) == 5 else ("unknown", guid)
            cards.append(CardRef(guid, ids[0], bool(level)))
        bound = NativeChoice(effect, effect_type, destination, minimum, maximum, tuple(cards),
                             tuple(option[3] for option in options), instance_keys=identities)
        if not set(targets) <= identities.keys():
            raise ValueError("选择目标不在面板候选中")
        eligible = equivalent_instances(bound)
        if any(card.instance_id in targets and card.card_id not in eligible for card in cards):
            raise ValueError("存在同名异定制、不同来源或效果不明的卡，无法安全选择目标")
        return bound

    def resume_choice(self, before, menus, choices):
        """Resume a receipt-bound panel, or verify a completely untouched panel."""
        self._check_host()
        self.inputs.require_submission()
        pending = self.inputs.pending
        self.inputs.restore_choice()
        index = len(pending.get("choices", ())) - int(bool(pending.get("awaiting_choice_close")))
        if len(menus) != len(choices) or not 0 <= index < len(menus):
            raise ValueError("无法唯一定位被中断的选牌步骤")
        menu = self._bind_menu(menus[index], choices[index], before)
        if pending.get("awaiting_choice_close"):
            check_choice_receipt(self._last_choice(), menu, choices[index], pending)
        if not pending.get("choice_progress") and not pending.get("awaiting_choice_close"):
            if len(menus) > 1 and not pending.get("choices"):
                raise ValueError("无法唯一定位被中断的选牌步骤")
            self._check_untouched(menu)
        return self._choices([(self._bind_menu(menus[i], choices[i], before), choices[i])
                              for i in range(index, len(menus))])

    def _last_choice(self):
        saved = self.inputs.pending["choices"][-1]
        return ChoiceReceipt(**{**saved, "slots": tuple(map(tuple, saved["slots"]))})

    def _check_untouched(self, menu):
        image = self.battle.capture()
        boxes = hif_choice_grid(image, expected_count=len(menu.cards))
        if _choice_selected_slot(image, boxes) is not None:
            raise ValueError("面板中已有选择，已暂停以免重复操作")
        text = "".join(row.text for row in self.battle.ocr(image, roi=(32, 110, 648, 260)))
        if "選択されていません" not in text.replace(" ", ""):
            raise ValueError("未确认选择面板处于空选状态")
        expected = Counter(card.card_id for card in menu.cards)
        actual = Counter(self.battle.choice_card_id(image, box, slot, expected) for slot, box in enumerate(boxes))
        if actual != expected:
            raise ValueError("选择面板的候选牌与保存记录不符")

    def _choice(self, data, selection, *, previous=None, following=None):
        battle = self.battle
        pending = self.inputs.pending
        panel = NATIVE_PANELS.get(data.effect_type)
        if panel is None:
            raise ValueError(f"未支持的塔选牌效果 {data.effect_type}")
        kind, heading, button = panel
        waiting_since = time.monotonic()

        def visible(image):
            self.check()
            if self._confirm(image, slow=time.monotonic() - waiting_since >= SLOW_DIALOG):
                return None
            if kind == ActionKind.CHOOSE_TARGET:
                shown = battle.native_target_choice_visible(image, heading)
            else:
                shown = battle.choice_visible(image, kind)
            if shown:
                return image, None
            result = battle.read_hiro_tower_settlement(image)
            return (None, result) if result and (result.score is not None or result.failed) else None

        def confirm(image):
            buttons = battle_choice_buttons(image)
            if buttons:
                return buttons[1]
            if kind == ActionKind.MOVE_CARD:
                return battle.target("ProduceMoveCards", image)
            return battle.choice_text(image, "IdolRoadChoiceCommit", rf".{{0,2}}(?:{button})", (180, 1105, 510, 150))

        def advanced(frame, prior, successor):
            return (successor is not None and following_choice_visible(
                battle, frame, prior, self._last_choice(), successor, headings=NATIVE_HEADINGS))

        def closed(frame):
            self.check()
            if confirm_move_limit(battle, frame, pending):
                return None
            if battle_choice_buttons(frame) is not None:
                return "next" if advanced(frame, data, following) else None
            return "closed" if not confirm(frame) else None

        def rebind(frame):
            self.check()
            if confirm_move_limit(battle, frame, pending):
                return None
            if battle_choice_buttons(frame) is not None:
                return (frame, None) if advanced(frame, previous, data) else None
            result = battle.read_hiro_tower_settlement(frame)
            return (None, result) if result and (result.score is not None or result.failed) else None

        def finish_panel():
            for key in ("choice_progress", "choice_scrolls", "awaiting_choice_close", "move_limit"):
                pending.pop(key, None)

        if not pending.get("awaiting_choice_close"):
            progress = pending.get("choice_progress", {})
            if progress.get("steps", {}).get("confirm", {}).get("job"):
                # A confirmed answer may predate the last receipt write. The
                # common handler returns that job without reopening its panel.
                image = battle.capture()
            else:
                image, result = battle.poll(visible, "tower-choice")
                if result:
                    return result
        with self.inputs.observe("choice"):
            if previous is not None and pending.get("awaiting_choice_close"):
                # As on the ordinary tower, keep the prior receipt until a
                # fresh observation also proves the following menu.
                image, result = battle.poll(rebind, "tower-choice-rebind")
                if result:
                    return result
                # Let the next menu's first input replace the saved boundary.
                # An interruption while reading its targets can then rebind.
                finish_panel()
            if not pending.get("awaiting_choice_close"):
                result = execute_native_choice(battle, image, data, kind, confirm=confirm, requested=selection.targets)
                check_choice_receipt(result, data, selection, pending)
                pending.setdefault("choices", []).append(asdict(result))
                if kind is ActionKind.MOVE_CARD and 0 < len(result.slots) < data.maximum:
                    pending["move_limit"] = {"move_job": result.job_id}
                pending["awaiting_choice_close"] = True
                self.inputs.save()
            if battle.poll(closed, "tower-choice-closed") == "closed":
                finish_panel()
                self.inputs.save()

    def _choices(self, choices):
        previous = None
        for index, (menu, selection) in enumerate(choices):
            following = choices[index + 1][0] if index + 1 < len(choices) else None
            pending = self.inputs.pending
            boundary = {key: pending[key] for key in (
                "awaiting_choice_close", "choice_progress", "choice_scrolls", "move_limit") if key in pending}
            try:
                result = self._choice(menu, selection, previous=previous, following=following)
            except TargetChanged:
                # The guard withdrew this point before prepare(). Re-read
                # just this menu, retaining any strokes that did reach Maa.
                if pending.get("sending"):
                    raise
                if (previous is not None and boundary.get("awaiting_choice_close")
                        and not pending.get("choice_progress") and not pending.get("awaiting_choice_close")):
                    pending.update(boundary)
                result = self._choice(menu, selection, previous=previous, following=following)
            if result:
                return result
            previous = menu

    def dispatch(self, before, move, menus, screen, *, on_ready=None):
        self._before_input()
        if self.pending_action is not None:
            raise ValueError("上一笔输入仍待观察，未重复派发")
        frame = before.frame
        if (not self.matches(screen, frame) or not screen.observation.frame_id
                or screen.observation.frame_id != self.battle.frame_id):
            raise ValueError("出牌前画面与路线不符")
        # Reject an unbindable target before the primary action opens a mandatory panel.
        choices = [(self._bind_menu(menu, selection, before), selection)
                   for menu, selection in zip(menus, move.choices, strict=True)]
        operation = move.token[0]
        if operation == "end":
            if not screen.observation.end_available:
                raise ValueError("无法确认结束回合")
            if on_ready:
                on_ready()
            job = self.skip_current(screen.observation.turns, purpose="tower-route-skip")
            if choices:
                return self._choices(choices)
            self._route_skip = _RouteSkip(screen, job, self.battle.frame_id, frame, time.monotonic())
            return
        if operation == "play":
            source = move.token[1]
            slot = choose_slot(frame.hand, self.hand(screen), source, position=before, playable=screen.observation.playable)
            if slot not in screen.observation.playable:
                raise ValueError("当前卡牌不可用，已停止")
            action = GameAction(ActionKind.PLAY_CARD, card_instance_id=frame.instances[source], source_slot=slot)
        elif operation == "drink":
            slot = move.token[1]
            items = [item for index, item in screen.observation.drinks if index == slot]
            if len(items) != 1 or not items[0] or slot not in (screen.observation.available_drinks or ()):
                raise ValueError("无法确认饮料位置")
            action = GameAction(ActionKind.USE_DRINK, drink_id=items[0], source_slot=slot)
        else:
            raise ValueError(f"不支持的动作 {operation}")
        if on_ready:
            on_ready()
        self.battle.live_screen = screen
        self.pending_action = action
        self.dialog_confirmed = False
        self._dismissal = None
        pending = self.inputs.pending
        pending.update(action=asdict(action), frame=screen.observation.frame_id, hand=screen.observation.hand)
        if operation == "drink":
            pending["drinks"] = screen.observation.drinks
        if operation == "play" and frame.hand.count(frame.hand[source]) > 1 and not _equivalent_copies(
                before, frame.hand[source]):
            # Order locates the planned instance, but a face-only rebind by the
            # host would not prove the identity of a differently edited copy.
            pending["fixed_slot"] = slot
        with self.inputs.observe("primary") as start:
            result = self.battle.submit(None, action)
        if isinstance(result, ExamReobserved):
            raise ValueError("派发时画面已变化，等待核对后态")
        if "fixed_slot" in pending and len(pending.get("taps", ())) == start:
            # An intent-only submission has no physical evidence. The session
            # cannot consume feedback, enter a menu or submit a second action.
            pending["job"] = None
        else:
            pending["job"] = self.inputs.completed(start, "confirm-card" if operation == "play" else "use-drink", result)
        self.inputs.save()
        if operation == "play" and not choices:
            tap = getattr(self.battle, "card_confirmation", None)
            issued = pending.get("taps", ())[start:]
            physical = pending.get("physical_card")
            # A host's last marker can outlive its dispatch. Only this step's
            # actual confirm job and bound original slot may arm the recheck.
            if (isinstance(tap, RecordedCardConfirmation) and issued
                    and (physical is None or physical["source_slot"] == slot)
                    and issued[-1]["run"] == self.inputs.owner and issued[-1]["frame"] == tap.frame_id
                    and type(tap.job) is int and issued[-1]["job"] == tap.job == pending["job"]
                    and issued[-1]["point"] == list(_center(tap.box))):
                self._route_select = _RouteSelection(tap, screen, frame, slot)
        if choices:
            self.inputs.require_submission()
        return self._choices(choices)
