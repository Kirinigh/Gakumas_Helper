"""Translate verified exam actions into fresh Maa input, with no coordinate replay."""

import time
from copy import deepcopy
from contextlib import contextmanager
from collections import Counter
from dataclasses import replace

from agent.live_decision.exam_hud import battle_choice_buttons
from agent.live_decision.exam_loop import ExamNoProgress, ExamReobserved
from agent.live_decision.hiro_maa_exam import _perception, confirmed_tower_job
from agent.live_decision.idol_road_maa import _CHOICE_CONFIRMS, _NATIVE_TARGET_EFFECTS, _center
from agent.live_decision.hif_choice_panel import hif_choice_grid, _choice_selected_slot
from agent.live_decision.idol_road_choice import RecordedCopyMenu, execute_native_choice
from agent.live_decision.idol_road_native import NativeChoice
from agent.live_decision.high_score.contracts import CardRef, ActionKind, GameAction
from agent.live_decision.high_score.gkms_master_forms import drink_id

from .engine import Face, action_index
from .seedlock import visible_grades

ATTRS = {"vocal": "Vo", "dance": "Da", "visual": "Vi"}

# The first tap can itself play a card. Opening a drink can never consume it.
# A submitted job still needs the independently observed successor in Session.
_SUBMITS = {
    ActionKind.PLAY_CARD: ("select-card", "retry-select-card", "confirm-card"),
    ActionKind.USE_DRINK: ("use-drink",),
    ActionKind.END_TURN: ("skip-turn", "tower-sample-skip", "tower-route-skip"),
}


def submitted_action(receipt, wanted):
    """Confirm both the saved action and its actual dispatch phase on reload."""
    phases = _SUBMITS[ActionKind(wanted)]
    return (receipt.get("action") == wanted and receipt.get("intent", wanted) == wanted
            and any(tap.get("phase") in phases for tap in receipt.get("taps", ())))


def choose_slot(expected, observed, slot):
    """Only rebind an unambiguous card when display order changes."""
    if type(slot) is not int or not 0 <= slot < len(expected):
        raise ValueError("出牌位置超出本回合手牌")
    if expected == observed:
        return slot
    if Counter(expected) != Counter(observed) or expected.count(expected[slot]) != 1:
        raise ValueError("手牌发生变化，无法唯一定位所选卡牌")
    return observed.index(expected[slot])


def _same_hand_effect(hand, guids):
    """The replay worker exports form, grade, customization count, growth history and panic cost."""
    first = hand.get(guids[0])
    return bool(first and len(first) >= 5 and all(value is not None for value in first)
                and all(hand.get(guid) == first for guid in guids[1:]))


class Playback:
    def __init__(self, battle, engine, check, report):
        self.battle = battle
        self.engine = engine
        self.check = check
        self.report = report
        self.catalog = getattr(battle, "card_catalog", None)
        self._check_host()
        self.faces = {cid: Face(*form) for form, ids in self.catalog.cards.items() for cid in ids}
        self.pending_action = None
        self.dialog_confirmed = False
        self.before_screen = None
        self.before_position = None
        self.receipt = None
        self.on_receipt = None

    def _check_host(self):
        if (getattr(self.battle, "algorithm", None) != "recorded"
                or getattr(self.battle, "guard_tower_controls", False) is not True
                or getattr(self.battle, "native_session", None) is not None
                or getattr(self.battle, "native_rules", None) is not None
                or getattr(self.battle, "pending_record", None) is not None
                or self.catalog is None or self.battle.card_catalog is not self.catalog):
            raise ValueError("重放只允许在独立的偶像之路重放会话执行")

    def _begin(self, screen, action):
        self._check_host()
        if self.pending_action is not None:
            raise ValueError("上次动作尚未核对，未重复派发")
        if not screen.observation.frame_id:
            raise ValueError("缺少本步原始画面编号")
        self.before_screen = self.battle.live_screen = screen
        self.pending_action = action
        self.dialog_confirmed = False
        self.receipt = dict(frame=screen.observation.frame_id, intent=action.kind.value, action=None,
                            slot=action.source_slot, card=action.card_instance_id, drink=action.drink_id,
                            taps=[], choices=[])

    def _save_receipt(self):
        if self.on_receipt is not None:
            self.on_receipt(deepcopy(self.receipt))

    def _click(self, dispatch, point, *, purpose, choice=False):
        # Preserve Maa's authorized controller, tap guard and original job. No synthetic
        # success on a missing return, and no dispatch through a replacement controller.
        self._check_host()
        self.check()
        if purpose == "hiro-network-retry":
            # Maa already journals this recovery. Its job cannot prove a card,
            # drink or SKIP was submitted, even if interrupted inside poll().
            return confirmed_tower_job(dispatch(point, purpose=purpose))
        taps = self.receipt["taps"]
        if not self.battle.frame_id or self.receipt.get("reobserved") or any(not row["job"] for row in taps):
            raise ValueError("无法核对上次派发，未继续点击")
        step = dict(phase=purpose, frame=self.battle.frame_id, job=None)
        taps.append(step)
        self._save_receipt()
        job = confirmed_tower_job(dispatch(point, purpose=purpose))
        if any(row["job"] == job for row in taps[:-1]):
            raise ValueError("未获得唯一的 Maa 点击回执")
        step["job"] = job
        if purpose in _SUBMITS[self.pending_action.kind]:
            self.receipt["action"] = self.pending_action.kind.value
        # For a selection, tap() persists the job and the corresponding panel
        # step together. Do not publish an intermediate contradictory checkpoint.
        if not choice:
            self._save_receipt()
        return job

    @contextmanager
    def _track_clicks(self, *, choice=False):
        dispatch = self.battle.click

        def click(point, *, purpose):
            return self._click(dispatch, point, purpose=purpose, choice=choice)

        providers = {"click": click}
        # The shared Maa reader may rebind a uniquely moved card immediately
        # before its first tap. Keep that physical slot in the same receipt.
        locate = getattr(self.battle, "current_card_target", None)
        if locate is not None and self.pending_action and self.pending_action.kind is ActionKind.PLAY_CARD:
            def bind(image, first, slot):
                target = locate(image, first, slot)
                if target is not None:
                    fresh, actual, _ = target
                    binding = self.receipt.get("card_binding")
                    if (fresh.observation.hand[actual] != first.observation.hand[slot]
                            or (binding and binding["source"] == "route_slot" and
                                (actual != slot or fresh.observation.hand != first.observation.hand))):
                        raise ValueError("当前出牌目标已变化")
                    self.receipt["slot"] = actual
                return target

            providers["current_card_target"] = bind
        with _perception(self.battle, **providers):
            yield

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
        if len(expected) == 1 and Counter(self.faces.get(cid) for cid in obs.hand) != Counter(expected[0].hand):
            groups = [self.catalog.cards.get(face, ()) for face in expected[0].hand]
            if len(groups) == len(obs.hand) and all(len(group) == 1 for group in groups):
                forms = Counter(group[0] for group in groups)
                corrected = self.battle.read_overlapping_forms(image, screen, forms).observation
                if len(corrected.hand) != len(obs.hand):
                    raise ValueError("重读时手牌数量发生变化")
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
                ids = self.catalog.cards.get(face, ())
                if len(ids) != 1:
                    raise ValueError("无法唯一绑定重叠手牌的强化形态")
                hand[slot] = ids[0]
                estimated.add(slot)
        if not estimated:
            return screen
        return replace(screen, observation=replace(
            obs, hand=tuple(hand), estimated_upgrade_slots=obs.estimated_upgrade_slots | estimated))

    def matches(self, screen, frame):
        observed = screen.observation
        statuses = dict(observed.statuses)
        return (observed.turns == frame.remaining and ATTRS.get(observed.attribute) == frame.attribute
                and observed.score == frame.score and observed.stamina == frame.stamina
                and observed.genki == frame.block and Counter(self.hand(screen)) == Counter(frame.hand)
                and ("good_impression_turns" not in statuses or statuses["good_impression_turns"] == frame.review)
                and ("motivation" not in statuses or statuses["motivation"] == frame.aggressive))

    def _confirm(self, image):
        if (self.pending_action is None or self.dialog_confirmed or not self.receipt
                or not self.receipt["action"] or self.receipt.get("reobserved")):
            return False
        response = self.battle.pending_dialog_button(image, self.pending_action)
        if not response or response[1] != "dialog-confirm":
            return False
        self.check()
        self._click(self.battle.click, _center(response[0]), purpose="tower-confirm-action")
        self.dialog_confirmed = True
        return True

    def wait(self, purpose, *, expected=(), remaining=None, settlement=False):
        self._check_host()
        previous = None
        last = None
        battle = self.battle

        def read(image):
            nonlocal previous, last
            self.check()
            if self._confirm(image):
                return None
            if settlement:
                result = battle.read_hiro_tower_settlement(image)
                if result and (result.score is not None or result.failed):
                    return result
                return None
            screen = battle.observe_live(image)
            if not screen:
                previous = None
                return None
            screen = self._overlaps(image, screen, expected)
            obs = screen.observation
            if remaining is not None and obs.turns != remaining:
                previous = None
                return None
            now = time.monotonic()
            key = (obs.turns, obs.attribute, obs.hand, obs.score, obs.stamina, obs.genki, obs.playable,
                   obs.drinks, obs.available_drinks, obs.end_available)
            last = f"剩余 {obs.turns} 回合，{obs.score} 分，体力 {obs.stamina}，手牌 {obs.hand}"
            if expected and not any(self.matches(screen, frame) for frame in expected):
                previous = None
                return None
            if self.pending_action is not None and self.before_screen is not None and self.battle.same_live(
                    self.before_screen, screen):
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
        try:
            screen = battle.poll(read, purpose, duration=duration)
        except ExamNoProgress as error:
            if last:
                detail = "未取得连续一致的识别结果"
                if expected:
                    frame = expected[0]
                    detail = (f"预计剩余 {frame.remaining} 回合，{frame.score} 分，体力 {frame.stamina}，"
                              f"元气 {frame.block}，手牌 {[self.engine.name(card) for card in frame.hand]}")
                raise ValueError(f"{purpose} 已暂停，画面与预期不符。{detail}。画面为{last}") from error
            raise
        if self.receipt is not None and self.pending_action is not None:
            if (not self.receipt["action"] or self.receipt.get("reobserved") or "menu" in self.receipt
                    or any(not row["job"] for row in self.receipt["taps"])):
                raise ValueError("原动作回执尚未核实")
            self.receipt["observed"] = (screen.observation.frame_id if hasattr(screen, "observation")
                                        else dict(score=screen.score, failed=screen.failed))
            self._save_receipt()
        self.pending_action = None
        self.before_screen = None
        self.before_position = None
        if hasattr(screen, "observation"):
            battle.live_screen = screen
        return screen

    def skip(self, screen):
        current = self.battle.live_screen
        if current is None or screen.observation != current.observation:
            raise ValueError("跳过所依据的画面已变化")
        return self.skip_current(screen.observation.turns)

    def skip_current(self, remaining, *, purpose="tower-sample-skip"):
        self.check()
        battle = self.battle
        fresh = battle.capture()
        skip = battle.current_skip(fresh, remaining)
        if not skip or not battle.recognition("ProduceRecognitionHealthFlag", fresh):
            raise ValueError("跳过前回合或按钮发生变化")
        source = battle.live_screen
        if source is None or source.observation.turns != remaining or not source.observation.end_available:
            raise ValueError("无法确认当前跳过步骤")
        self._begin(source, GameAction(ActionKind.END_TURN))
        return self._click(battle.click, _center(skip), purpose=purpose)

    def _bind_menu(self, menu, selection, before):
        effect, effect_type, destination, minimum, maximum, options = menu
        if effect_type not in (9, 24, 187) and effect_type not in _NATIVE_TARGET_EFFECTS:
            raise ValueError("未支持的选牌效果")
        if (selection.effect != effect or not minimum <= len(selection.targets) <= maximum
                or len(set(selection.targets)) != len(selection.targets)):
            raise ValueError("选择步骤与当前效果不符")
        cards = []
        candidates = {}
        for guid, cid, level, _ in options:
            ids = self.catalog.cards.get((cid, level), ())
            if len(ids) != 1 or not guid or guid in candidates:
                raise ValueError("选择面板卡牌无法映射")
            candidates[guid] = ids[0]
            cards.append(CardRef(guid, ids[0], bool(level)))
        args = (effect, effect_type, destination, minimum, maximum, tuple(cards),
                tuple(option[3] for option in options))
        for guid in selection.targets:
            if guid not in candidates:
                raise ValueError("选择面板缺少路线指定的实例")
            twins = tuple(other for other, face in candidates.items() if face == candidates[guid])
            if len(twins) == 1:
                continue
            # The order of a thumbnail menu is independent of the hand. Only
            # copying equal sources leaves both original instances in place.
            if effect_type not in (21, 30) or maximum != 1 or not _same_hand_effect(before.hand, twins):
                if any(before.hand.get(other) != before.hand.get(guid) for other in twins):
                    raise ValueError("存在同名异定制卡，无法安全选择目标")
                raise ValueError("选择面板的同面实例无法区分")
            if any((zone or "").lower() != "hand" or before.hand[other][:2] != (cid, grade)
                   for other, cid, grade, zone in options if other in twins):
                raise ValueError("选择面板的同面实例来源或形态不符")
            return RecordedCopyMenu(*args, twins)
        return NativeChoice(*args)

    def resume_choice(self, before, menus, choices):
        """Only the same in-memory dispatch can resume a known panel."""
        self.check()
        self._check_host()
        if (before != self.before_position or self.pending_action is None or not self.receipt
                or self.receipt.get("reobserved") or not self.receipt["action"]
                or any(not tap["job"] for tap in self.receipt["taps"])):
            raise ValueError("缺少当前原动作回执，未继续选牌")
        if len(menus) != 1 or len(choices) != 1:
            raise ValueError("无法唯一定位被中断的选牌步骤")
        menu = self._bind_menu(menus[0], choices[0], before)
        if self.receipt["choices"]:
            recorded = self.receipt["choices"][0]
            if (len(self.receipt["choices"]) != 1 or recorded["effect"] != menu.effect
                    or tuple(guid for _, guid in recorded["slots"]) != choices[0].targets):
                raise ValueError("已派发的选择与目标不符")
            return
        pending = self.receipt.get("menu")
        if not pending or pending.get("effect") != menu.effect or tuple(pending["targets"]) != choices[0].targets:
            raise ValueError("缺少当前选择步骤的回执")
        if pending.get("choice_progress"):
            return self._choice(before, menus[0], choices[0])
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
        return self._choice(before, menus[0], choices[0])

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

        progress = self.receipt.setdefault("menu", dict(effect=selection.effect, targets=selection.targets))
        self._save_receipt()
        prior = progress.get("choice_progress", {}).get("steps", {})
        copying = data.effect_type in (21, 30) and data.maximum == 1 and selection.targets
        commit = ("cancel-move-choice" if not selection.targets else
                  "confirm-recorded-copy" if copying else "confirm-move-choice")
        preview = ("preview-recorded-copy" if copying else
                   "preview-move-choice" if data.maximum > 1 else "select-move-choice")
        phases = {"confirm": commit, "preview": preview, "select": "select-move-choice"}

        def verified(frame, job, phase):
            return job and phase and any(tap["job"] == job and tap["frame"] == frame and tap["phase"] == phase
                                         for tap in self.receipt["taps"])

        for key, step in prior.items():
            if not verified(step.get("frame"), step.get("job"), phases.get(key.partition("-")[0])):
                raise ValueError("选牌任务与原动作回执不符")
        image = None if "confirm" in prior else battle.poll(visible, "tower-choice")
        with self._track_clicks(choice=True):
            result = execute_native_choice(
                battle, image, data, kind, confirm=confirm, requested=selection.targets,
                replay_record=(progress, self._save_receipt),
            )
        if (result.effect != data.effect or tuple(guid for _, guid in result.slots) != selection.targets
                or not verified(result.frame_id, result.job_id, commit)):
            raise ValueError("选择回执与预期不符")
        self.receipt["choices"].append(vars(result))
        self.receipt.pop("menu")
        self._save_receipt()
        battle.poll(lambda frame: True if not battle_choice_buttons(frame) and not confirm(frame) else None,
                    "tower-choice-closed")

    def _action(self, before, move, screen, *, binding=None):
        frame, obs = before.frame, screen.observation
        if not self.matches(screen, frame):
            raise ValueError("出牌前画面与路线不符")
        if before.ended or frame.remaining <= 0 or obs.frame_id != self.battle.frame_id:
            raise ValueError("当前回合或前态画面已失效")
        action_index(move.token)
        operation = move.token[0]
        if operation == "end":
            if not obs.end_available:
                raise ValueError("当前无法结束回合")
            return GameAction(ActionKind.END_TURN)
        if operation == "play":
            source = move.token[1]
            slot = choose_slot(frame.hand, self.hand(screen), source)
            if self.faces[obs.hand[slot]] != frame.hand[source]:
                raise ValueError("目标牌的强化形态尚未绑定")
            if slot not in obs.playable or frame.actions <= 0:
                raise ValueError("当前卡牌不可用，已停止")
            if len(frame.instances) != len(frame.hand) or Counter(frame.instances) != Counter(before.hand.keys()):
                raise ValueError("路线手牌实例顺序不符")
            guid = frame.instances[source]
            twins = [key for key, face in zip(frame.instances, frame.hand, strict=True) if face == frame.hand[source]]
            if any(not key or before.hand[key][:2] != frame.hand[source] for key in twins):
                raise ValueError("路线手牌与实例不符")
            if len(twins) > 1:
                # A play token addresses an ordered hand slot, unlike a menu thumbnail.
                # Non-equivalent edits need the actual verified step, never a face-only rebind.
                same = _same_hand_effect(before.hand, twins)
                trace = getattr(self.engine, "trace", None)
                if not same and (trace is None or not 0 <= before.index < len(trace.moves)
                                 or trace.positions[before.index] != before or trace.moves[before.index] != move
                                 or slot != source or self.hand(screen) != frame.hand):
                    raise ValueError("无法按图像区分同名异定制或成长卡")
                if binding is not None:
                    binding.update(source="equivalent" if same else "route_slot", requested=guid,
                                   observed_guid=None, candidates=twins)
            return GameAction(ActionKind.PLAY_CARD, card_instance_id=guid, source_slot=slot)
        slot = move.token[1]
        items = [item for position, item in obs.drinks if position == slot]
        item = items[0] if len(items) == 1 else None
        expected = self.engine.document.get("drink_ids", ())
        if not item or slot not in (obs.available_drinks or ()) or slot >= len(expected) or not expected[slot]:
            raise ValueError("无法确认饮料位置")
        if item != expected[slot] and drink_id(self.battle.kernel.drinks.get(item), native=True) != expected[slot]:
            raise ValueError("当前饮料与路线指定的瓶子不符")
        return GameAction(ActionKind.USE_DRINK, drink_id=item, source_slot=slot)

    def dispatch(self, before, move, menus, screen):
        self.check()
        self._check_host()
        binding = {}
        action = self._action(before, move, screen, binding=binding)
        # Reject unknown or ambiguous selections before committing the parent action.
        pairs = tuple(zip(menus, move.choices, strict=True))
        for menu, selection in pairs:
            self._bind_menu(menu, selection, before)
        self._begin(screen, action)
        if binding:
            self.receipt["card_binding"] = binding
        self.before_position = before
        with self._track_clicks():
            try:
                outcome = self.battle.submit(before, action)
            except ExamNoProgress as error:
                taps = self.receipt["taps"]
                if (str(error) != "idol_road_no_progress:target-select" or not taps or not taps[-1]["job"]
                        or taps[-1]["phase"] not in ("select-card", "retry-select-card")):
                    raise
                # A SELECT can disappear because the first tap already played the card.
                # Only the actual menu, next observed screen or result can settle it.
                self.check()
                outcome = None
        if isinstance(outcome, ExamReobserved):
            self.receipt["reobserved"] = True
            self._save_receipt()
            raise ValueError("宿主已重读现场，尚未确认原动作，未继续选择")
        if not self.receipt["taps"] or not self.receipt["taps"][-1]["job"]:
            raise ValueError("缺少原动作的 Maa 派发回执")
        if self.receipt["taps"][-1]["phase"] not in _SUBMITS[action.kind]:
            raise ValueError("派发回执与实际动作不符")
        for menu, selection in pairs:
            self._choice(before, menu, selection)
        return self.receipt
