"""培育奖励。流程和界面参数对照 matto49/hiro-gakumas-hero df0d2ae9
produce/hif.py（AGPL-3.0-or-later，部分流程源自 kotones-auto-assistant，GPL-3.0）。
"""

import logging
from dataclasses import replace

from agent.production.loop.errors import ResumeBlocked
from agent.production.produce.ops import dispatch
from agent.production.contracts.action import Action, ActionKind
from agent.production.contracts.execution import ExecutionResult

logger = logging.getLogger(__name__)


def _center(item):
    point = item.rect.center
    return int(point.x), int(point.y)


def _pick(action):
    choices = action.args.get("pick_indexes")
    return int(choices[0]) if choices else -1


def _card_ids(fields):
    return tuple(row.get("card_id") for row in (fields or {}).get("options") or ())


def _dialog_button(image, label):
    from agent.production.vision import ocr

    for word in ocr.screen_texts(image):
        if word.rect.center.y > 1100 and word.text.strip().endswith(label):
            return _center(word)
    return None


class RewardPages:
    """HIF、初、NIA 共用。普通三选一经宿主提交，两个卡格弹窗单独核对选中和离页。"""

    MAX_REROLLS_PER_PAGE = 5
    REROLL_BUTTON = (611, 1096)
    SHORT_READ_RETRIES = 3
    RESIDUAL_PICK_S = 30.0
    RESIDUAL_TAP = (12, 12)
    SELECT_RETRIES = 4
    SELECT_RETRY_WAIT = 0.5
    LEGEND_PICK_READS = 3
    LEGEND_PICK_WAIT = 5.0
    COPY_WAIT = 5.0
    PITEM_READS = 3
    PITEM_CUSTOM_WAIT = 6.0
    POUCH_KANJI = {"red": "赤", "green": "緑", "yellow": "黄"}
    POUCH_NAME = {color: f"ポーチ（{name}）" for color, name in POUCH_KANJI.items()}
    exclude_failures = 0
    _rerolls_this_page = 0
    _short_reads = 0

    def _stage(self) -> str:
        mode = "qualify" if self.scenario == "qualify" else "main"
        return f"{mode}，已完成 {self.exam_count} 场考试"

    def _record_reward(self, obs, decision, result, start):
        from . import hif

        elapsed = (hif.time.monotonic() - start) * 1000
        self.s.record(obs, decision=decision, execution=result, timings_ms={"total": elapsed})

    def _remember_card(self, card_id):
        if card_id is None:
            return
        key = str(card_id)
        self.deciders.picked_musts.add(key)
        counts = getattr(self.deciders, "farm_picked", None)
        if counts is not None:
            counts[key] += 1

    def _reward_choice(self, scene, image, fields, size):
        # 过渡页进奖励时状态可能仍停在旧页。用当前观测等待字段归入新页，不多拍一帧。
        item = scene == "SELECT_PITEM"
        for _ in range(3 if item else 5):
            obs = self.s.observe(scene=scene, img=image, fields=fields)
            state = self.s.state
            if item:
                if state.page.name == scene and state.page_fields.get("pitems"):
                    break
            elif state.page_fields.get("candidates") or not (fields.get("options") or fields.get("candidates")):
                break
        return obs, self.deciders.decide(scene, self.s.state, n_options=size)

    def _confirm_acquire(self, tries: int = 3) -> int:
        from . import hif

        count = hif.ops.confirm_acquire(tries)
        if count:
            self.s.recover("tap_no_effect", f"逐步提交后「受け取る」未按下，补点 {count} 次")
        return count

    def _pick_index(self, d, n: int, fallback: int) -> int:
        if d.action.kind is ActionKind.ACTIVATE_EFFECT and 0 <= (pick := _pick(d.action)) < n:
            return pick
        for candidate in d.candidates:
            action = candidate.action
            if action.kind is ActionKind.ACTIVATE_EFFECT and action.args.get("pick_indexes"):
                alt = _pick(action)
                if alt != fallback:
                    d.warnings.append(f"{d.action} 暂不支持执行，改拿决策候选里的第 {alt} 项")
                return alt if 0 <= alt < n else fallback
        return fallback

    def _reroll_confirm(self, d, timeout: float = 4.0) -> bool:
        from . import hif

        until = hif.time.monotonic() + timeout
        while hif.time.monotonic() < until:
            hif.sleep(0.8)
            prompt = hif.ops.reroll_confirm_action(hif.screen_texts(hif.device.screenshot()))
            if prompt is None:
                continue
            kind, button, cost = prompt
            if kind == "cost" and button is None:
                raise ResumeBlocked(f"再抽選确认框上有消耗字样「{cost}」，又没读到キャンセル：不点，停下")
            dispatch(hif.device.click, _center(button))
            if kind == "cost":
                d.warnings.append(f"再抽選确认框上有消耗字样「{cost}」：点了キャンセル，不刷新")
                self.s.note(f"再抽選确认框上有消耗字样「{cost}」，点キャンセル")
                return False
            break
        return True  # 已关闭确认提示的账号没有弹窗。

    def _reroll(self, obs, d, t0: float, *, page="SELECT_CARD", taps=None) -> bool:
        from . import hif

        left = self.s.state.page_fields.get("rerolls_left")
        if left == 0:
            d.warnings.append("刷新次数已用完（识别为 0），改为拿卡")
            return False
        for word in hif.screen_texts(hif.device.screenshot()):
            if ("抽選" in word.text or "再抽" in word.text) and word.rect.center.x > 360 and word.rect.center.y > 900:
                target = _center(word)
                break
        else:
            if not left:
                d.warnings.append("没找到「再抽選」按钮且刷新次数未识别，改为拿卡")
                return False
            target = self.REROLL_BUTTON
        dispatch(hif.device.click, target)
        if not self._reroll_confirm(d):
            return False
        hif.sleep(1.5)
        self._rerolls_this_page += 1
        result = ExecutionResult(
            d.action, ok=True, taps=[list(target)] if taps is None else list(taps), page_before=page, page_after=page,
            expected_transition=True, seconds=round(hif.time.monotonic() - t0, 3),
        )
        self._record_reward(obs, d, result, t0)
        return True

    def _change_offer(self, obs, decision, options, start):
        """交回领取动作使用的观察、决策及起点。候选已更换时返回主循环。"""
        can_refresh = self._rerolls_this_page < self.MAX_REROLLS_PER_PAGE
        if decision.action.kind is ActionKind.REROLL:
            if can_refresh and self._reroll(obs, decision, start):
                return None
            state = self.s.state
            exhausted = replace(state, page_fields={**state.page_fields, "rerolls_left": 0})
            choice = self.deciders.decide("SELECT_CARD", exhausted, n_options=len(options))
            reason = f"刷新没做成（本页已刷 {self._rerolls_this_page} 次），按刷新已用完重新决策"
            decision = replace(choice, warnings=[*choice.warnings, reason])
        if decision.action.kind is not ActionKind.EXCLUDE_CARD:
            return obs, decision, start

        failed = None
        if self.exclude_failures >= 2:
            decision = replace(decision, warnings=[*decision.warnings, "カード除去 本局已连续失败，改用再抽選"])
        elif self.s.state.page_fields.get("excludes_left") == 0:
            return obs, decision, start
        else:
            from . import hif, card_exclude

            last = None

            def shoot():
                nonlocal last
                last = hif.device.screenshot()
                return last

            index = int(decision.action.args.get("pick_index", 0))
            result = card_exclude.exclude_card(index, candidates=[_center(o) for o in options], shoot=shoot)
            self._record_reward(obs, decision, result, start)
            if result.ok:
                self.exclude_failures = 0
                return None
            self.exclude_failures += 1
            failed = f"カード除去失败（{result.error}），改为拿卡"
            if last is not None:
                # 除去已经单独记账。后续重抽或领取复用其最后一帧，不把旧候选记作新读数。
                start = hif.time.monotonic()
                obs = self.s.observe(scene="SELECT_CARD", img=last, fields=False, save_frame=False, page_source="exclude_fallback")
        if can_refresh and self._reroll(obs, replace(decision, action=Action(ActionKind.REROLL)), start):
            return None
        if failed:
            decision = replace(decision, warnings=[*decision.warnings, failed])
        return obs, decision, start

    def _dismiss_acquired(self, message):
        from . import hif

        if self.s is not None:
            self.s.recover("page_misjudged", message)
        dispatch(hif.device.click, self.RESIDUAL_TAP)
        hif.sleep(1.0)

    def _read_offer(self):
        from agent.production.vision import extract, card_select

        from . import hif

        image = hif.device.screenshot()
        overlay = hif._acquire_overlay(image)
        if overlay is not None:
            self._dismiss_acquired(f"选卡页上叠着获得演出（{overlay.get('name')}），点空白等它过去，不再选")
            return None
        for attempt in range(4):
            if attempt:
                hif.sleep(1.0)
                image = hif.device.screenshot()
            options = extract.select_card_options(image)
            if options:
                break
        else:
            self.s.recover("missing_fields", "三选一页没找到候选卡，回主循环重新观测")
            return None

        recommended = card_select.recommended_index(image, options)
        suggested = options[recommended] if recommended is not None else None
        # 卡名在淡入时会晚于可点击框出现。保留识别最多的一帧，位置继续取最后读到的非空结果。
        best_count = -2
        for attempt in range(self.SELECT_RETRIES + 1):
            if attempt:
                hif.sleep(self.SELECT_RETRY_WAIT)
                image = hif.device.screenshot()
                options = extract.select_card_options(image) or options
            raw, _ = extract.extract("SELECT_CARD", image)
            ids = _card_ids(raw)
            count = sum(map(bool, ids)) if ids else -1
            if count > best_count:
                best_count, best_image, best_fields, best_ids = count, image, dict(raw or {}), ids
            if best_count == len(best_ids):
                break
        last = getattr(self, "_last_pick", None)
        known = set(filter(None, best_ids))
        if last and known and len(best_ids) <= len(last[0]) and known.issubset(last[0]):
            age = hif.time.monotonic() - last[1]
            if age < self.RESIDUAL_PICK_S:
                self._dismiss_acquired(f"选卡页候选与 {age:.0f}s 前刚拿过的那页相同，当获得后的残留画面，不再选")
                return None
        best_fields["recommended"] = recommended
        return best_image, best_fields, options, suggested, best_ids

    def _take_card(self, index, choice, ids):
        from . import hif, card_ops

        target = _center(choice)
        received = None
        sent = False

        def submit():
            nonlocal received, sent
            # 新一组已经开始领取，不能把两组共有的卡当成上一组残影。
            if getattr(self, "_last_pick", None):
                self._last_pick = None
            received = hif.ops.fast_acquire(target)
            if received is False and self._settings_dialog("SELECT_CARD"):
                received = hif.ops.fast_acquire(target)
            sent = received is not False  # None: receive dispatched, close not observed.
            if received is False:
                selected = card_ops.card_select_commit(choice.rect)
                confirmed = self._confirm_acquire()
                sent = bool(confirmed)
                received = selected or sent
            return received

        result = self._act(submit, Action.activate_effect(index), page_before="SELECT_CARD", taps=[list(target)])
        if result.ok and received is False:
            return replace(result, ok=False, error="「受け取る」一直是灰的，没领到卡")
        # The animation can outlast the receive button. Its short-lived marker
        # never updates the deck or authorises another claim.
        if result.ok or (sent and result.page_after == "SELECT_CARD"):
            self._last_pick = (ids, hif.time.monotonic())
        if result.ok:
            self._remember_card(getattr(choice.card, "_id", None))
        return result

    def on_select_card(self, ctx=None):
        from . import hif

        start = hif.time.monotonic()
        offer = self._read_offer()
        if offer is None:
            return
        image, fields, options, suggested, ids = offer
        # 判页时可能只认出部分候选。补读后也必须确认换组，不能让旧领取再触发一次决策。
        receipts = getattr(self, "route_receipts", None)
        if receipts and (receipts.pending or {}).get("page") == "SELECT_CARD":
            if not receipts.reward_changed(fields=fields):
                from ..runtime.loop import STAY

                return STAY
            receipts.clear()
        size = len(options)
        obs, decision = self._reward_choice("SELECT_CARD", image, fields, size)
        self._note_fallback("SELECT_CARD", decision)
        remaining = self._change_offer(obs, decision, options, start)
        if remaining is None:
            return
        obs, decision, start = remaining
        index = self._pick_index(decision, size, -1)
        if index not in range(size):
            if size < 3 and self._short_reads < self.SHORT_READ_RETRIES:
                self._short_reads += 1
                self.s.recover("missing_fields", f"选卡页只读到 {size} 张候选、决策序号越界，重新观测（第 {self._short_reads} 次）")
                hif.sleep(1.0)
                return
            self._stop("SELECT_CARD", f"决策没给出可拿的候选（{decision.action}，来源 {decision.source}）", obs=obs, decision=decision)
        self._short_reads = self._rerolls_this_page = 0
        choice = options[index]
        self.rec.log(
            "select_card", image=image, options=[hif._card_summary(row.card) for row in options],
            recommended=hif._card_summary(suggested.card) if suggested else None,
            choice=hif._card_summary(choice.card), source=decision.source, reason=decision.reason,
        )
        result = self._take_card(index, choice, ids)
        self._record_reward(obs, decision, result, start)

    @staticmethod
    def _no_dup(card_id: str) -> bool:
        from agent.production.state.catalog import catalog

        try:
            return any(row.get("noDeckDuplication") for row in catalog().by_id("ProduceCard", card_id))
        except Exception:
            # 主表未给出的限制不能作为过滤依据。
            logger.debug("未取得 %s 的重複不可标记", card_id, exc_info=True)
            return False

    def on_legend_card_pick(self, ctx=None):
        self._grid_reward("LEGEND_CARD_PICK", "獲得", self.LEGEND_PICK_WAIT)

    def on_skill_card_copy(self, ctx=None):
        self._grid_reward("SKILL_CARD_COPY", "コピー", self.COPY_WAIT)

    def _grid_reward(self, scene, button, timeout):
        from agent.production.vision import deck

        from . import hif

        start = hif.time.monotonic()
        copy = scene == "SKILL_CARD_COPY"
        for attempt in range(self.LEGEND_PICK_READS + 1):
            if attempt:
                hif.sleep(1.0)
            image = hif.device.screenshot()
            cells = deck.read_card_dialog(image)["cards"]
            if cells and all(cell.get("card_id") for cell in cells):
                break
        cards = cells
        if copy:
            cards = [row for row in cells if row.get("card_id") and not self._no_dup(str(row["card_id"]))]
            if not cards:
                self._stop(scene, f"「コピー」页没有能复制的卡（读到 {len(cells)} 格，重複不可的都排除了）")
        elif not cards:
            self.s.recover("missing_fields", "「SELECT 獲得」没读到卡格，回主循环重新观测")
            return

        # 决策序号在过滤后的列表里，点位仍取原始格，不能按压缩后的序号重新推算。
        options = [dict(slot=i, card_id=c.get("card_id"), upgrade=c.get("upgrade") or 0) for i, c in enumerate(cards)]
        fields = dict(options=options, recommended=None, rerolls_left=0, excludes_left=0)
        obs, decision = self._reward_choice("SELECT_CARD", image, fields, len(cards))
        self._note_fallback("SELECT_CARD", decision)
        index = self._pick_index(decision, len(cards), -1)

        def stop(message):
            self._stop(scene, message, obs=obs, decision=decision)

        if index not in range(len(cards)) or not cards[index].get("card_id"):
            reason = "「コピー」决策没给出要复制的卡" if copy else "「SELECT 獲得」决策没给出能拿的卡"
            stop(f"{reason}（{decision.action}，来源 {decision.source}）")
        chosen = cards[index]
        x, y, width, height = chosen["rect"]
        position = [x + width // 2, y + height // 2]
        taps = []
        for _ in range(2):
            taps.append(dispatch(hif.device.click, position))
            hif.sleep(1.0)
            image = hif.device.screenshot()
            selected = deck.read_card_dialog(image).get("selected_card") or {}
            if selected.get("card_id") == chosen["card_id"]:
                break
        else:
            stop(f"「{button}」点了 {chosen.get('name')}，选中的读成 {selected.get('name')}，不提交")
        submit = _dialog_button(image, button)
        if submit is None:
            stop(f"底部没找到「{button}」按钮")

        def confirm():
            return dispatch(hif.device.click, submit)

        # 选中卡格仍可重读。只有最后的领取或复制会改变牌组，跨任务复用同一笔派发回执。
        receipts = getattr(self, "route_receipts", None)
        taps.append(receipts.submit(self.s, scene, confirm, point=submit) if receipts else confirm())
        deadline = hif.time.monotonic() + timeout
        left = False
        while hif.time.monotonic() < deadline:
            hif.sleep(0.5)
            after = hif.device.screenshot()
            if deck.read_card_dialog(after).get("selected_card") is None and _dialog_button(after, button) is None:
                left = True
                break
        result = ExecutionResult(
            Action.activate_effect(index), ok=left, taps=taps,
            waited_s=round(hif.time.monotonic() - start, 2), page_before=scene,
        )
        if left and not copy:
            self._remember_card(chosen["card_id"])
        self.rec.log(
            scene.lower(), image=image, options=[row.get("name") for row in cards], choice=chosen.get("name"),
            source=decision.source, reason=decision.reason,
        )
        self._record_reward(obs, decision, result, start)
        if left and receipts:
            receipts.clear()

    @staticmethod
    def _is_custom_pitem_title(text: str) -> bool:
        title = text.replace("　", "").replace(" ", "")
        return "カスタム" in title and ("選択して" in title or "カスタム後を選択" in title)

    def _pitem_frame(self, force_custom: bool = False):
        from agent.production.vision import pitem_custom

        from . import hif

        until = hif.time.monotonic() + self.PITEM_CUSTOM_WAIT
        while True:
            image = hif.device.screenshot()
            texts = [word.text for word in hif.screen_texts(image)]
            custom = force_custom or any(map(self._is_custom_pitem_title, texts))
            if not custom or all(pitem_custom.candidates_present(image)) or hif.time.monotonic() >= until:
                return image, texts, custom
            hif.sleep(0.5)

    def _custom_options(self, img, options: list[dict]) -> list[dict]:
        from agent.production.vision import pitem_custom

        color = self.s.state.page_fields.get("pouch_color")
        if not color:
            color = next((row["color"] for row in options if row.get("color")), "yellow")
        names = pitem_custom.custom_names(img, self.POUCH_KANJI.get(color, "黄"))
        # 定制页未读到名字的格子仍标为 custom，不能当成同色的普通背包。
        return [
            dict(options[i] if i < len(options) else {}, name=name, slot=i, custom=True)
            for i, name in enumerate(names)
        ]

    def on_select_pitem(self, ctx, *, custom: bool = False):
        from agent.production.vision import extract

        from . import hif, card_ops

        start = hif.time.monotonic()
        for _ in range(self.PITEM_READS):
            image, _, customize = self._pitem_frame(force_custom=custom)
            raw, _ = extract.extract("SELECT_PITEM", image)
            fields = dict(raw or {})
            options = fields.get("options") or []
            if customize:
                options = self._custom_options(image, options)
            else:
                options = [dict(row, name=row.get("name") or self.POUCH_NAME.get(row.get("color"))) for row in options]
            fields["options"] = options
            size = len(options) or 3
            obs, decision = self._reward_choice("SELECT_PITEM", image, fields, size)
            index = _pick(decision.action)
            if decision.action.kind is not ActionKind.WAIT and index in range(size):
                break
            hif.sleep(1.0)
        else:
            self._stop(
                "SELECT_PITEM",
                f"重读 {self.PITEM_READS} 次决策仍没给出合法的 P 道具（{decision.action}，来源 {decision.source}：{decision.reason}）",
                obs=obs, decision=decision,
            )
        self._note_fallback("SELECT_PITEM", decision)
        acquired = None

        def submit():
            nonlocal acquired
            acquired = card_ops.pitem_commit(None, index)
            return acquired

        result = self._act(submit, Action.activate_effect(index), page_before="SELECT_PITEM", taps=[])
        if acquired is False and result.ok:
            result = replace(result, ok=False, error="P 道具领取未确认")
        self._record_reward(obs, decision, result, start)
