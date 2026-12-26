"""Translate verified exam actions into fresh Maa input, with no coordinate replay."""

import time
from collections import Counter
from dataclasses import replace, dataclass

from agent.live_decision.exam_hud import battle_choice_buttons
from agent.live_decision.exam_loop import ExamNoProgress
from agent.live_decision.hiro_maa_exam import confirmed_tower_job
from agent.live_decision.idol_road_maa import _CHOICE_CONFIRMS, _NATIVE_TARGET_EFFECTS, TowerScreen, _center
from agent.live_decision.hif_choice_panel import hif_choice_grid, _choice_selected_slot
from agent.live_decision.idol_road_choice import execute_native_choice
from agent.live_decision.idol_road_native import NativeChoice
from agent.live_decision.high_score.contracts import CardRef, ActionKind, GameAction

from .engine import Face
from .seedlock import visible_grades

ATTRS = {"vocal": "Vo", "dance": "Da", "visual": "Vi"}
# Same no-effect window as pinned Hiro exec.exam.CHANGE_TIMEOUT.
SKIP_CHANGE_TIMEOUT = 8.


@dataclass
class _RouteSkip:
    """One acknowledged tap, valid only while observing that dispatch."""
    source: TowerScreen
    job: int
    last_frame: str
    unchanged_since: float | None = None


def choose_slot(expected, observed, slot):
    """Only rebind an unambiguous card when display order changes."""
    if expected == observed:
        return slot
    if Counter(expected) != Counter(observed) or expected.count(expected[slot]) != 1:
        raise ValueError("手牌发生变化，无法唯一定位所选卡牌")
    return observed.index(expected[slot])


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
        self._route_skip = None

    def _check_host(self):
        if (self.battle.algorithm != "recorded" or self.battle.native_session is not None
                or self.battle.native_rules is not self.catalog or not self.battle.guard_tower_controls):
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

    def _confirm(self, image):
        if self.pending_action is None or self.dialog_confirmed:
            return False
        response = self.battle.pending_dialog_button(image, self.pending_action)
        if response:
            self._route_skip = None
        if not response or response[1] != "dialog-confirm":
            return False
        self.check()
        self.battle.click(_center(response[0]), purpose="tower-confirm-action")
        self.dialog_confirmed = True
        return True

    def _observe_skip(self, image, screen):
        tap = self._route_skip
        battle = self.battle
        prior = tap.source.observation
        if screen is None:
            # During payouts the turn counter can advance before the hand
            # and score. That is enough to rule out a retry, never to advance.
            turns = battle.remaining_turns(image)
            if turns is not None and turns != prior.turns:
                self._route_skip = None
            tap.unchanged_since = None
            return
        obs = screen.observation
        if (not battle.same_live(tap.source, screen) or not obs.end_available
                or obs.playable != prior.playable or obs.available_drinks != prior.available_drinks
                or obs.rejected_score is not None):
            self._route_skip = None
            return
        if not obs.frame_id or obs.frame_id in (tap.last_frame, prior.frame_id) or obs.frame_id != battle.frame_id:
            tap.unchanged_since = None
            return
        tap.last_frame = obs.frame_id
        now = time.monotonic()
        if tap.unchanged_since is None:
            tap.unchanged_since = now
            return
        if now - tap.unchanged_since < SKIP_CHANGE_TIMEOUT:
            return
        # Consume the allowance before any further input, even on a lost
        # receipt. Never reuse the original button coordinates.
        self._route_skip = None
        self._check_host()
        skip = battle.current_skip(image, prior.turns)
        if (not skip or battle_choice_buttons(image) or not battle.recognition("ProduceRecognitionHealthFlag", image)
                or obs.frame_id != battle.frame_id):
            return
        self.check()
        job = confirmed_tower_job(battle.click(_center(skip), purpose="tower-route-skip-retry"))
        if job == tap.job:
            raise ValueError("结束回合的补点回执重复，已暂停")

    def wait(self, purpose, *, expected=(), remaining=None, settlement=False):
        previous = None
        last = None
        battle = self.battle
        route_skip = self._route_skip
        if route_skip and not settlement:
            if len(expected) != 1 or expected[0].remaining == route_skip.source.observation.turns:
                route_skip = self._route_skip = None
        transitioning = False

        def read(image):
            nonlocal previous, last, transitioning
            self.check()
            if self._confirm(image):
                previous = None
                transitioning = True
                return None
            if settlement:
                result = battle.read_hiro_tower_settlement(image)
                if result:
                    self._route_skip = None
                    return result if result.score is not None or result.failed else None
                if self._route_skip is not None:
                    self._observe_skip(image, battle.observe_live(image))
                return None
            screen = battle.observe_live(image)
            if self._route_skip is not None:
                self._observe_skip(image, screen)
            if not screen:
                transitioning = True
                previous = None
                return None
            if route_skip:
                # A SKIP may already have restored stamina while the old
                # turn number, score and hand are still on the screen.
                transitioning = not battle.same_live(route_skip.source, screen)
            screen = self._overlaps(image, screen, expected)
            obs = screen.observation
            if remaining is not None and obs.turns != remaining:
                return None
            now = time.monotonic()
            key = (obs.turns, obs.attribute, obs.hand, obs.score, obs.stamina, obs.genki, obs.playable)
            last = obs
            if expected and not any(self.matches(screen, frame) for frame in expected):
                previous = None
                return None
            if previous is None or previous[0] != key:
                previous = key, now
                return None
            if now - previous[1] < .18:
                return None
            return screen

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
                # Allow one observation-only window at the timeout boundary.
                self.check()
                self._route_skip = None
                self.pending_action = None
                return battle.poll(read, purpose, duration=SKIP_CHANGE_TIMEOUT)

        try:
            screen = poll()
        except ExamNoProgress as error:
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
        self.pending_action = None
        if hasattr(screen, "observation"):
            battle.live_screen = screen
        return screen

    def skip(self, screen):
        self.skip_current(screen.observation.turns)

    def skip_current(self, remaining, *, purpose="tower-sample-skip"):
        self.check()
        battle = self.battle
        fresh = battle.capture()
        skip = battle.current_skip(fresh, remaining)
        if not skip or not battle.recognition("ProduceRecognitionHealthFlag", fresh):
            raise ValueError("跳过前回合或按钮发生变化")
        self.pending_action = GameAction(ActionKind.END_TURN)
        self.dialog_confirmed = False
        return battle.click(_center(skip), purpose=purpose)

    def _bind_menu(self, menu, selection, before):
        effect, effect_type, destination, minimum, maximum, options = menu
        cards = []
        forms = {}
        for guid, cid, level, _ in options:
            ids = self.battle.native_rules.cards.get((cid, level), ())
            if len(ids) != 1:
                raise ValueError("选择面板卡牌无法映射")
            local_id = ids[0]
            # Two identical thumbnails with different customizations cannot be
            # distinguished by a face-only menu.
            identity = before.hand.get(guid, (cid, level))
            # The engine writes "[]" for an unedited opening card and null
            # for a generated one. Keep applied growth and panic cost distinct.
            if len(identity) == 5 and identity[2:4] == (0, None):
                identity = (*identity[:3], "[]", identity[4])
            if local_id in forms and forms[local_id] != identity:
                if any(other[0] in selection.targets and other[1:3] == (cid, level) for other in options):
                    raise ValueError("存在同名异定制卡，无法安全选择目标")
            forms[local_id] = identity
            cards.append(CardRef(guid, local_id, bool(level)))
        return NativeChoice(effect, effect_type, destination, minimum, maximum, tuple(cards),
                            tuple(option[3] for option in options))

    def resume_choice(self, before, menus, choices):
        """Resume only an untouched panel matching the complete expected candidate set."""
        if len(menus) != 1 or len(choices) != 1:
            raise ValueError("无法唯一定位被中断的选牌步骤")
        menu = self._bind_menu(menus[0], choices[0], before)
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
        self._choice(before, menus[0], choices[0])

    def _choice(self, before, menu, selection):
        battle = self.battle
        data = self._bind_menu(menu, selection, before)
        kind = {9: ActionKind.MOVE_CARD, 24: ActionKind.FREE_PLAY, 187: ActionKind.PAID_PLAY}.get(
            data.effect_type, ActionKind.CHOOSE_TARGET)
        if kind == ActionKind.CHOOSE_TARGET:
            heading, button = _NATIVE_TARGET_EFFECTS[data.effect_type]
        else:
            button = _CHOICE_CONFIRMS[kind]

        def visible(image):
            self.check()
            if self._confirm(image):
                return None
            if kind == ActionKind.CHOOSE_TARGET:
                shown = battle.native_target_choice_visible(image, heading)
            else:
                shown = battle.choice_visible(image, kind)
            return image if shown else None

        def confirm(image):
            buttons = battle_choice_buttons(image)
            if buttons:
                return buttons[1]
            if kind == ActionKind.MOVE_CARD:
                return battle.target("ProduceMoveCards", image)
            return battle.choice_text(image, "IdolRoadChoiceCommit", rf".{{0,2}}(?:{button})", (180, 1105, 510, 150))

        image = battle.poll(visible, "tower-choice")
        result = execute_native_choice(battle, image, data, kind, confirm=confirm, requested=selection.targets)
        if tuple(guid for _, guid in result.slots) != selection.targets:
            raise ValueError("选择回执与预期不符")
        battle.poll(lambda frame: True if not battle_choice_buttons(frame) and not confirm(frame) else None,
                    "tower-choice-closed")

    def dispatch(self, before, move, menus, screen):
        self.check()
        frame = before.frame
        if not self.matches(screen, frame):
            raise ValueError("出牌前画面与路线不符")
        operation = move.token[0]
        if operation == "end":
            job = self.skip_current(screen.observation.turns, purpose="tower-route-skip")
            self._route_skip = _RouteSkip(screen, confirmed_tower_job(job), self.battle.frame_id)
            return
        if operation == "play":
            source = move.token[1]
            slot = choose_slot(frame.hand, self.hand(screen), source)
            if slot not in screen.observation.playable:
                raise ValueError("当前卡牌不可用，已停止")
            action = GameAction(ActionKind.PLAY_CARD, card_instance_id=frame.instances[source], source_slot=slot)
        elif operation == "drink":
            slot = move.token[1]
            item = dict(screen.observation.drinks).get(slot)
            if not item or slot not in screen.observation.available_drinks:
                raise ValueError("无法确认饮料位置")
            action = GameAction(ActionKind.USE_DRINK, drink_id=item, source_slot=slot)
        else:
            raise ValueError(f"不支持的动作 {operation}")
        self.battle.live_screen = screen
        self.pending_action = action
        self.dialog_confirmed = False
        self.battle.submit(None, action)
        for menu, selection in zip(menus, move.choices, strict=True):
            self._choice(before, menu, selection)
