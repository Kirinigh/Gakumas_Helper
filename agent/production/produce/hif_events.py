"""培育授業、外出和事件选项。提交、验证和记录由共用培育宿主负责。

行为依据 matto49/hiro-gakumas-hero df0d2ae9 produce/hif.py (AGPL-3.0-or-later)
及其中标注的 kotones-auto-assistant 培育流程 (GPL-3.0)。
"""

import logging
from functools import partial

from agent.production.loop.errors import ResumeBlocked
from agent.production.produce.ops import dispatch
from agent.production.contracts.action import Action, ActionKind
from agent.production.contracts.decision import Decision

logger = logging.getLogger(__name__)


def _center(rows, index):
    for row in rows:
        if row.get("index") == index and row.get("center"):
            x, y = row["center"]
            return int(x), int(y)
    return None


def _unread(rows):
    for row in rows:
        if not row.get("effect"):
            row["effect_unread"] = True


def _after_preview_click(core, rows, row):
    """弹出说明有延迟。两帧都没离开且最后一帧确实选中目标，才归属说明。"""
    from agent.production.vision import classify

    from . import hif

    label = (row.get("text") or "")[:4]
    for delay in (core.PREVIEW_WAIT_S, core.PREVIEW_RECHECK_S):
        hif.sleep(delay)
        image = hif.device.screenshot()
        boxes = hif.ops.ocr_boxes(image)
        if not classify.option_regions(image) and not (label and any(label in b[0] for b in boxes)):
            return "left", None
    if not core._is_selected(image, row["center"][1]):
        core.s.note(f"EVENT_CHOICE：第 {row['index'] + 1} 项未选中，暂停预览")
        return "abort", None
    if not core._same_event(boxes, rows):
        return "left", None
    return None, boxes


def _dialogue_decision(decision, fields):
    rows = fields.get("choices") or []
    if decision.action.kind is not ActionKind.WAIT or not fields.get("dialogue_only") or len(rows) < 2:
        return decision
    last = rows[-1]
    return Decision(
        Action.event_select(last["index"]),
        f"纯台词：{len(rows)} 项都没有效果，选第 {last['index'] + 1} 项「{last.get('text') or ''}」",
        "rule",
        0.6,
        warnings=[*decision.warnings, f"决策器给的是 {decision.action}（{decision.reason}）"],
        decider="event_choice",
    )


class EventPages:
    OPTION_WAIT_S = 2.0
    PREVIEW_WAIT_S = 0.8
    PREVIEW_RECHECK_S = 0.5
    SELECTED_DY = 40

    def on_study(self, ctx=None):
        self._event_page("STUDY", partial(self._event_commit, outing=False), len(self._event_options()))

    def on_outing(self, ctx=None):
        self._event_page("OUTING", partial(self._event_commit, outing=True), len(self._event_options()))

    def on_event_choice(self, ctx=None):
        self._event_page("EVENT_CHOICE", partial(self._event_commit, outing=False), len(self._event_options()), page_kind="INITIAL_CHOICE")

    def _event_page(self, page: str, commit_index, n_options: int | None = None, page_kind: str | None = None):
        from . import hif

        started = hif.time.monotonic()
        obs = self.s.observe(scene=page)
        fields = self.s.state.page_fields
        if page_kind is not None:
            fields["page_kind"] = page_kind
        rows = fields.get("choices") or []
        if n_options is not None and n_options < len(rows):
            self.s.note(f"{page}：可见按钮 {n_options} 个，按识别到的 {len(rows)} 个选项决定")
            # 灰色项可能在任意位置消失，不能再把按钮序号当作选项序号。
            aligned = 0 if any(r.get("disabled") for r in rows) else n_options
            commit_index = partial(self._commit_partial_menu, page, rows, aligned, commit_index)
            n_options = len(rows)

        if page == "EVENT_CHOICE":
            preview = self._preview_event_effects(rows)
            strikes = self._event_strikes(rows, preview)
            if strikes >= 2:
                raise ResumeBlocked("事件选项：连着两次读不准哪项是选中态，停下交给人（再点可能确认到没选的那项）")
            if preview == "left" or strikes:
                self.s.note("EVENT_CHOICE：已离开当前事件" if preview == "left" else "EVENT_CHOICE：预览选中态不明，下一拍重读")
                return
            if preview is not None:
                n_options = len(rows)
                commit_index = partial(self._confirm_preview, rows)

        decision = self.deciders.decide(page, self.s.state, n_options=n_options)
        if page == "EVENT_CHOICE":
            decision = _dialogue_decision(decision, self.s.state.page_fields or {})
        self._note_fallback(page, decision)
        action = decision.action
        select = action.kind is ActionKind.EVENT_SELECT
        index = int(action.args.get("select", -1)) if select else -1
        if not select or (n_options is not None and not 0 <= index < n_options):
            self._stop(page, f"决策没给出合法选项（{action}，共 {n_options} 项，来源 {decision.source}）", obs=obs, decision=decision)

        # 预览不会替代本次选择。所有提交都交给路由的 _act，页面未变化时仍需校验。
        result = self._act(partial(commit_index, index), Action.event_select(index), page_before=page, taps=[], trust_commit=False)
        elapsed = hif.time.monotonic() - started
        self.s.record(obs, decision=decision, execution=result, timings_ms={"total": elapsed * 1000})

    def _event_options(self) -> list:
        from agent.production.vision import classify

        from . import hif

        deadline = hif.time.monotonic() + self.OPTION_WAIT_S
        while True:
            buttons = classify.option_regions(hif.device.screenshot())
            if buttons or hif.time.monotonic() >= deadline:
                return buttons
            hif.sleep(0.4)

    def _event_commit(self, i: int, *, outing: bool) -> None:
        from . import hif

        buttons = self._event_options()
        if i not in range(len(buttons)):
            raise ValueError(f"选项 {i} 不在 {len(buttons)} 个按钮里")
        hif.device.double_click(*buttons[i].center)
        hif.sleep(2)
        if outing:
            self._outing_ap_check()

    def _commit_partial_menu(self, page, rows, aligned, by_button, index):
        from . import hif

        if index < aligned:
            return by_button(index)
        point = _center(rows, index)
        if point is None:
            return False
        for _ in range(2):
            dispatch(hif.device.click, point)
            hif.sleep(0.5)
        if page == "OUTING":
            self._outing_ap_check()
        return True

    def _confirm_preview(self, rows, index) -> bool:
        """仅在当前帧确定选中目标时确认，未选中时先选择再核对。"""
        from . import hif

        point = _center(rows, index)
        if point is None:
            return False
        image = hif.device.screenshot()
        if not self._same_event(hif.ops.ocr_boxes(image), rows):
            return False
        selected = self._selected_y(image)
        if selected is None:
            return False
        if abs(point[1] - selected) > self.SELECTED_DY:
            dispatch(hif.device.click, point)
            hif.sleep(0.6)
            if not self._still_here(hif.device.screenshot(), rows, point[1]):
                return False
        dispatch(hif.device.click, point)
        hif.sleep(2)
        return True

    @staticmethod
    def _selected_y(img) -> int | None:
        from agent.production.vision import event

        fields = event.read_event_choice_page(img)
        point = _center(fields.get("choices") or [], fields.get("selected"))
        return point[1] if point is not None else None

    def _is_selected(self, img, y) -> bool:
        selected = self._selected_y(img)
        return selected is not None and abs(int(y) - selected) <= self.SELECTED_DY

    def _still_here(self, img, choices: list, y) -> bool:
        from . import hif

        return self._is_selected(img, y) and self._same_event(hif.ops.ocr_boxes(img), choices)

    @staticmethod
    def _same_event(boxes, choices: list) -> bool:
        """与培育路由的未决回执一致，允许说明框遮住至多一半的选项。"""
        words = [box[0] for box in boxes]
        prefixes = [str(row["text"])[:4] for row in choices if row.get("text")]
        hits = sum(any(prefix in word for word in words) for prefix in prefixes)
        return bool(prefixes) and hits * 2 >= len(prefixes)

    def _event_strikes(self, choices: list, preview) -> int:
        key = tuple(str(r.get("text") or "") for r in choices)
        previous = getattr(self, "_event_aborts", 0) if getattr(self, "_event_abort_key", None) == key else 0
        self._event_abort_key = key
        self._event_aborts = previous + 1 if preview == "abort" or (previous and preview is None) else 0
        return self._event_aborts

    def _preview_event_effects(self, choices: list) -> int | str | None:
        from agent.production.vision import event

        from . import hif

        fields = self.s.state.page_fields or {}
        targets = [r for r in choices if r.get("center") and not r.get("disabled")]
        if fields.get("dialogue_only") or len(targets) < 2 or all(r.get("effect") for r in targets):
            return None
        initial = next((r["index"] for r in targets if r.get("selected")), None)
        if initial is None and not fields.get("none_selected"):
            _unread(targets)
            self.s.note("EVENT_CHOICE：认不出选中项，跳过效果预览")
            return None

        labels = [r.get("text") or "" for r in choices]
        ys = [int(r["center"][1]) for r in choices if r.get("center")]
        clicked = False
        # 原选中项排最后。若从全未选开始，按原位置从上至下读取。
        for target in sorted(targets, key=lambda row: row["index"] == initial):
            image = hif.device.screenshot()
            boxes = hif.ops.ocr_boxes(image)
            if not self._same_event(boxes, choices):
                return "left"
            first_empty = initial is None and not clicked
            if first_empty and not event.read_event_choice_page(image).get("none_selected"):
                self.s.note("EVENT_CHOICE：当前帧无法确认所有选项均未选中")
                _unread(targets)
                return None
            x, y = map(int, target["center"])
            selected = self._selected_y(image)
            if selected is None and not first_empty:
                self.s.note("EVENT_CHOICE：看效果途中认不出选中项，不再点")
                return "abort" if clicked else None
            if selected is None or abs(y - selected) > self.SELECTED_DY:
                dispatch(hif.device.click, (x, y))
                clicked = True
                status, boxes = _after_preview_click(self, choices, target)
                if status:
                    return status
            effect = event.effect_above(boxes, y, labels, ys) or None
            target.update(effect=effect, effect_unread=effect is None)
            for row in choices:
                row["selected"] = row is target
            last = target["index"]
            self.s.note(f"EVENT_CHOICE：第 {last + 1} 项「{target.get('text') or ''}」的效果为{effect or '（没读到）'}")
        fields["selected"] = last
        return last

    def _outing_ap_check(self) -> None:
        from . import hif

        deadline = hif.time.monotonic() + 3
        while hif.time.monotonic() < deadline:
            image = hif.device.screenshot()
            if hif.tpl("InProduce.OutingApMaxOutDialog.Title").exists(image):
                logger.info("外出：AP 已满确认框，点确定")
                hif.tap("InProduce.OutingApMaxOutDialog.ButtonConfirm", image, hif.device.click)
            hif.sleep(0.1)

    def on_outing_stamina_max(self, ctx=None):
        from . import hif

        for word in hif.screen_texts(hif.device.screenshot()):
            if hif.button_text(word.text, "選択する") and word.rect.center.y > 1080:
                self.s.note("体力已满：按已做的决策继续（選択する），回复效果不生效")
                dispatch(hif.device.click, word.rect.center)
                hif.sleep(1.0)
                return
        self._stop("OUTING_STAMINA_MAX", "体力已满确认框：没读到「選択する」，不点")
