"""GKH 培育页宿主，供 HIF、初与 NIA 的路线类组合。

页面字段、节拍和选项规则对照 matto49/hiro-gakumas-hero df0d2ae9
的 produce/hif.py（AGPL-3.0-or-later，KAA 培育部分 GPL-3.0）。
考试由路由交给 Live Core。这里只接收会话的实际结算。
"""

import re
import time
from dataclasses import replace

import numpy as np

from agent.production import preferences

from . import ops
from .ops import button_text
from .hif_deck import DeckPages
from .hif_shop import ShopPages
from .hif_retry import (
    RetryPages,
    _dialog_on,
    retry_cost,
    _forced_title,
    retry_tickets,
    retry_button_greyed,
    screen_retries_left,
)
from ..contracts import Action, Decision, ActionKind, ExecutionResult
from .hif_drinks import DrinkPages
from .hif_events import EventPages
from .hif_resume import ProduceHistory
from ..vision.ocr import Box, find_text, screen_texts
from .hif_rewards import RewardPages
from ..loop.errors import ResumeBlocked
from ..devices.active import Loop, sleep, device
from ..devices.active import clock as active_clock
from ..vision.ui_templates import box, tap, tpl, normalize

__all__ = [
    'HifCore', 'UnhandledPage', 'OcrUnavailable', 'PageLeft', 'ACTION_REQUIRED', 'STOP_TAIL_WAIT',
    'Action', 'ActionKind', 'Decision', 'ExecutionResult', 'box', 'tap', 'tpl', 'find_text', 'screen_texts',
    'device', 'ops', 'interval_hp_goal', 'button_text', 'retry_button_greyed', 'retry_tickets', 'retry_cost',
    'screen_retries_left', '_dialog_on', '_forced_title',
]

ACTION_KEY_FIELDS = ('stamina', 'produce_point', 'params')
ACTION_REQUIRED = (*ACTION_KEY_FIELDS, 'options')
TAP_RETRIES = 2
REWARD_SKIP_CANCEL = (218, 1160)
REWARD_SKIP_CONFIRM_AREA = (360, 1000, 360, 280)
EXAM_END_SETTLE = 2.
EXAM_END_LOOP_TIMEOUT = 90.
STOP_TAIL_WAIT = '已存帧，停下等你决定'
_ACTION = 'ACTION_SELECT'
_GUIDANCE = 'SPECIAL_GUIDANCE'
_RANKING = 'HIF_FINALS_RANKING'


class UnhandledPage(ResumeBlocked):
    """保存检查点并把未决页面交还任务。"""


class OcrUnavailable(UnhandledPage):
    """当前文字识别器的自测也没有读到数字。"""


class PageLeft(Exception):
    def __init__(self, page):
        self.page = page
        super().__init__(page)


def _page_name(page):
    return page.get('name') if isinstance(page, dict) else getattr(page, 'name', None)


def _pending_only(state, name):
    return (_page_name(getattr(state, 'pending_page', None)) == name
            and _page_name(getattr(state, 'page', None)) != name)


def _acquire_overlay(img):
    if isinstance(img, np.ndarray):
        from ..vision.deck import read_acquire_popup

        return read_acquire_popup(normalize(img), art=False)


def _card_summary(card):
    if card is not None:
        return dict(name=card.name, id=card._id, upgraded=bool(card.upgrade_count), effect=card.effect_display_text)


def drink_full_auto():
    return preferences.get('GKH_DRINK_FULL_AUTO', '1').strip() != '0'


def _drink_skip_done(boxes):
    visible = [b.text for b in boxes if b.text.strip()]
    return any('スキップ' in t for t in visible) or bool(visible) and all('所持上限' not in t for t in visible)


def _confirm_on_top(img):
    from ..vision.pages import reward_skip_on_top

    return reward_skip_on_top(img)


def _tap_reward_skip_confirm(img):
    if tap('Common.ButtonConfirm', img, device.click):
        return True
    target = find_text(img, lambda text: button_text(text, '決定'), rect=REWARD_SKIP_CONFIRM_AREA)
    if target is None:
        return False
    ops.dispatch(device.click, target.rect.center)
    return True


def interval_hp_goal(deciders, max_hp):
    target = getattr(deciders, 'interval_target_hp', None) or 0
    return max(max_hp // 2 + 1, min(target, max_hp))


def _elapsed(start):
    return {'total': (time.monotonic() - start) * 1000}


def _chosen_button(action, buttons):
    """同一属性课程优先和决策的 SP 一致。没有对应标记时沿用同课程同属性。"""
    if action.kind is not ActionKind.PRODUCE_NEXT:
        return None
    args = action.args
    alternate = None
    for button in buttons:
        if button.option != args.get('option') or button.attr != args.get('attr'):
            continue
        if button.option != 'training' or bool(button.sp) == bool(args.get('sp')):
            return button
        if alternate is None:
            alternate = button
    return alternate


class HifCore(ProduceHistory, RetryPages, DeckPages, RewardPages, DrinkPages, EventPages, ShopPages):
    """只消费路线注入的会话、记录器和已绑定的 Maa 输入端。"""

    UNAVAILABLE_OPTIONS = ()
    ACTION_WAIT_RETRIES = 3
    NO_ACTION_PAGE_MAX_S = 60.
    NO_ACTION_GAP_S = 30.
    MAX_CUSTOMIZE_STEPS = 4
    EXAM_SCENE_SETTLE_S = 6.
    _no_action_since = _no_action_last = None
    _match_button = staticmethod(_chosen_button)

    def __init__(self, *, scenario, idol, session, recorder, main_attr=None, produce_id=None):
        from ..brain.state import profile_for

        self.s, self.rec = session, recorder
        self.main_attr, self.produce_id = main_attr, produce_id
        self.retries_used, self.op_failed = session.retries_used, session.op_failed
        self.exclude_failures, self.last_dialog_pick = 0, None
        self.scenario, self.profile = scenario, profile_for(idol)
        self.deciders = self._make_deciders(self.profile, main_attr=self.main_attr, unavailable_options=self.UNAVAILABLE_OPTIONS,
                                            change_controlled=True)
        self._restore_run()
        self.rec.log('strategy_init', idol=idol, profile=getattr(self.profile, 'idol_id', None), llm=None)

    def _make_deciders(self, profile, **kwargs):
        from ..brain.deciders import ProduceDeciders

        return ProduceDeciders(profile, None, **kwargs)

    def _stop(self, page, why, *, obs=None, decision=None, exc=UnhandledPage, tail='已存帧，停止运行，需要补逻辑'):
        evidence = self.s.observe(scene=page, fields=False, save_frame=True)
        self.s.recover('unhandled', f'{page}：{why}')
        self.s.record(evidence if obs is None else obs, decision=decision)
        raise exc(f'{page}：{why}。{tail}')

    def _note_fallback(self, page, d):
        if d.source == 'fallback':
            self.s.recover('llm_invalid', f'{page}：{(d.warnings or [d.reason])[0]}')

    def _act(self, commit, action, *, page_before, taps, expect=None, trust_commit=True, same_page_changed=None):
        """日程按钮未消失或事件双击后仍在原页时，在本次选择内按原上限补按。"""
        attempts = 1 + TAP_RETRIES if page_before == _ACTION or not trust_commit else 1
        submitted_once = False
        for attempt in range(attempts):
            retry_selection = not trust_commit and attempt + 1 < attempts
            try:
                submitted = commit() is not False
            except TimeoutError as error:
                self.s.note(f'commit 超时：{error}')
                submitted = None
            except ValueError:
                if not attempt or trust_commit:
                    raise
                # 重找事件按钮时可能已经离页，复核上一次操作，不把识别错误当作成功。
                retry_selection = False
                submitted = False
            result = self.s.verify(action, page_before=page_before, taps=taps, expect=expect,
                                   retries=attempt, left_ok=trust_commit and submitted is True)
            if submitted is False:
                if submitted_once and result.ok:
                    return result
                # 预览选中态可能晚于点击。仍在原事件时由 commit 重读选项和选中态。
                if not retry_selection or result.page_after != page_before or result.ok:
                    return replace(result, ok=False, error=f'{page_before} 未提交本次动作')
            elif result.ok:
                return result
            submitted_once = submitted_once or submitted is True
            if submitted and result.page_after == page_before and same_page_changed and same_page_changed():
                return replace(result, ok=True, expected_transition=True, error=None)
            if submitted and trust_commit:
                # 公开课结果也可能判为日程页。已确认原按钮消失就不再点原坐标。
                choice = getattr(self, 'last_action_choice', None)
                if page_before == _ACTION and choice and (choice.option == 'rest' or choice.template):
                    self.s.note(f'{action} 已完成日程操作，原页面签名仍在')
                    return replace(result, ok=True, expected_transition=None, error=None)
                return result
            self.s.recover('tap_no_effect', f'{action} 第 {attempt + 1} 次操作后页面仍是 {page_before}')
            if attempt + 1 < attempts:
                device.screenshot()
        return result

    def _settings_dialog(self, where):
        from ..loop import skip_settings

        outcome = skip_settings.handle(ops.ocr_boxes(device.screenshot()), shoot=device.screenshot,
                                       ocr=ops.ocr_boxes, click=device.click, sleep=sleep)
        if not outcome:
            return False
        self.s.note(f"{where} 中途弹了设置框「{outcome['kind']}」：{'已点決定' if outcome['ok'] else '没点成決定'}")
        return bool(outcome['ok'])

    def reset_no_action_wait(self):
        self._no_action_since = self._no_action_last = None

    def _no_action_page_wait(self):
        now = active_clock()
        if self._no_action_last is None or now - self._no_action_last > self.NO_ACTION_GAP_S:
            self._no_action_since = now
        self._no_action_last = now
        elapsed = now - self._no_action_since
        if elapsed > self.NO_ACTION_PAGE_MAX_S:
            return False
        self.s.recover('page_misjudged', f'当前没有行动按钮且关键字段缺失，已等 {elapsed:.0f} 秒，交回主循环重判')
        sleep(1.)
        return True

    def _with_page_buttons(self, buttons):
        from ..vision.action_buttons import ActionButton

        result = list(buttons)
        found = {(button.option, button.attr) for button in buttons}
        for item in (self.s.state.page_fields or {}).get('options') or ():
            key = item.get('option'), item.get('attr')
            if key in found or not key[0] or not item.get('center'):
                continue
            x, y = map(int, item['center'])
            result.append(ActionButton(*key, item.get('sp'), Box(x - 40, y - 40, x + 40, y + 40), ''))
            found.add(key)
        return result

    def _unresolved_action(self, obs, buttons, decision):
        from ..vision.ocr import ocr_health
        from ..runtime.loop import STAY

        if not (self.s.state.page_fields or {}).get('options') and (failure := ocr_health()):
            self._stop(_ACTION, f'文字识别失效（{failure}），选项读不出，重开进程续跑',
                       obs=obs, decision=decision, exc=OcrUnavailable)
        if not buttons and any(obs.fields.get(field) is None for field in ACTION_KEY_FIELDS) and self._no_action_page_wait():
            return STAY
        self._stop(_ACTION, f'选行动重读 {self.ACTION_WAIT_RETRIES} 次决策仍是 Wait（{decision.reason}）', obs=obs, decision=decision)

    def _choose_action(self, decision, buttons):
        primary = decision.action
        choice = self._match_button(primary, buttons)
        if choice or primary.kind is not ActionKind.PRODUCE_NEXT:
            return choice
        self.s.recover('page_misjudged', f'选行动：{primary} 不在画面上的可用行动里')
        for candidate in decision.candidates:
            if candidate.action != primary and (choice := self._match_button(candidate.action, buttons)):
                decision.warnings.append(f'首选 {primary} 无法执行，改用候选 {candidate.action}')
                return choice
        decision.warnings.append(f'画面没有首选及候选行动，可用 {[b.label for b in buttons]}')

    def on_action_select(self, ctx=None):
        from .action_select import action_commit
        from ..vision.action_buttons import available_actions

        start = time.monotonic()
        for attempt in range(self.ACTION_WAIT_RETRIES + 1):
            if attempt:
                sleep(self.SELECT_RETRY_WAIT)
                device.screenshot()
            obs = self.s.observe_complete(_ACTION, ACTION_REQUIRED)
            if not attempt:
                self._maybe_review_deck()
            buttons = self._with_page_buttons(available_actions(device.screenshot()))
            decision = self.deciders.decide(_ACTION, self.s.state)
            if decision.action.kind is not ActionKind.WAIT:
                break
        else:
            return self._unresolved_action(obs, buttons, decision)

        self.reset_no_action_wait()
        if decision.action.kind is ActionKind.PRODUCE_NEXT and decision.action.args.get('option') == 'special_guidance':
            self.s.record(obs, decision=decision, timings_ms=_elapsed(start))
            if self._special_guidance(obs):
                return
            decision = self.deciders.decide(_ACTION, self.s.state)
            decision = replace(decision, warnings=[*decision.warnings, '特別指導 没进去，改用候选'])

        choice = self._choose_action(decision, buttons)
        self.last_action_choice = choice
        fields = self.s.state.page_fields or {}
        self.last_action_options = list(fields.get('options') or ())
        self.last_exam_next = fields.get('exam_next') or getattr(self, 'last_exam_next', None)
        self.rec.log('action_select', image=self.s.img, choice=choice.label if choice else None,
                     available=[button.label for button in buttons], source=decision.source, reason=decision.reason)
        if choice is None:
            self._stop(_ACTION, f'决策 {decision.action} 和全部候选在画面上都没有对应按钮', obs=obs, decision=decision)
        result = self._act(lambda: action_commit(choice), decision.action, page_before=_ACTION, taps=[list(choice.rect.center)])
        self.s.record(obs, decision=decision, execution=result, timings_ms=_elapsed(start))
        if (self.s.state.produce or {}).get('declined_options'):
            self.s.state.produce = {k: v for k, v in self.s.state.produce.items() if k != 'declined_options'}

    def on_special_guidance(self, ctx=None):
        self._special_guidance(None, entered=True)

    def _special_guidance(self, obs, *, entered=False, customize=None, leave=None):
        from . import special_guidance as sg

        if not entered:
            opened = sg.enter(dict(self.s.state.page_fields))
            if opened is not None and not opened.ok:
                self.s.recover('tap_no_effect', f'特別指導 没进去：{opened.error}')
                return False
        for _ in range(self.MAX_CUSTOMIZE_STEPS):
            start = time.monotonic()
            for _ in range(12):
                page = self.s.observe(scene=_GUIDANCE)
                if self.s.state.page_fields.get('cards'):
                    break
                if not sg._to_grid(sg._runner(None, None, None, time.monotonic, sleep, None, True), tries=3):
                    sleep(1.)
            if self.s.left_page(_GUIDANCE, page, ('cards',)) is not None:
                return True
            decision = self.deciders.decide(_GUIDANCE, self.s.state)
            if decision.action.kind is not ActionKind.CUSTOMIZE_CARD:
                self.s.record(page, decision=decision, timings_ms=_elapsed(start))
                break
            args = decision.action.args
            result = (customize or sg.customize)(int(args.get('card_index', args.get('index'))), int(args.get('item_index', 0)),
                                                 levels=int(args.get('levels') or 1), cards=self.s.state.page_fields.get('cards'))
            self.s.record(page, decision=decision, execution=result, timings_ms=_elapsed(start))
            if not result.ok:
                self.s.recover('tap_no_effect', f'特別指導 定制失败：{result.error}')
                if result.page_after != _GUIDANCE:
                    return True
                break
        outcome = (leave or sg.leave)()
        if not outcome.ok:
            self._stop(_GUIDANCE, f'特別指導 退不出来：{outcome.error}')
        return True

    def on_practice_entered(self, ctx):
        self._stop('PRACTICE', 'H.I.F 不应出现练习课程页')

    def _settle_exam_scene(self, scene, *, clock=time.monotonic, sleep=sleep):
        from ..vision.scene import classify_current

        until = clock() + self.EXAM_SCENE_SETTLE_S
        while scene != 'HIF_EXAM' and clock() < until:
            sleep(.5)
            scene = classify_current().scene
        return scene

    def _fix_exam_label(self, label):
        fixed = self.s.state.exam_session.label
        if fixed and fixed != label and re.fullmatch(r'qualify-[1-3]', fixed):
            if label.startswith('lesson-'):
                self.lesson_count = self.lesson_count - 1
            self.exam_count = int(fixed[-1])
            return fixed
        return label

    def _r1_done_in_trace(self):
        from agent.live_decision.live_core.finals import first_round_recorded

        return first_round_recorded(self.s.trace)

    @staticmethod
    def _ranking(image):
        from ..vision.pages import classify_page

        hit = classify_page(image)
        if hit and hit[0] == _RANKING:
            return hit[1]

    def _record_round_result(self, img, label, seen):
        if label in ('r1', 'r2'):
            from agent.route.hif_exam import record_hif_result

            record_hif_result(self, img, label, seen, self._ranking(img))

    def _finals_retry(self, img, label, *, page=None):
        if label not in ('r1', 'r2'):
            return False
        from agent.route.hif_exam import retry_ranked_result

        return retry_ranked_result(self, img, label, self._ranking(img) if page is None else page)

    def on_finals_ranking(self, ctx=None):
        # 本战的正式入口由路线层按同一张新帧处理。其他分段只接续本页。
        img = device.screenshot()
        fields = self._ranking(img)
        if not fields:
            return
        key = fields.get('kind'), fields.get('finals_round')
        if key == getattr(self, '_last_ranking', None):
            self._ranking_repeats += 1
            if self._ranking_repeats > self.RANKING_REPEAT_MAX:
                return
        else:
            self._last_ranking, self._ranking_repeats = key, 0
            self.s.record(self.s.observe(scene=_RANKING, img=img, fields=fields, save_frame=True))
        if fields.get('kind') == 'final':
            self._retry_interrupted = False
            if self._finals_retry(img, 'r2', page=fields) or self._retry_interrupted:
                return
        texts = screen_texts(img)
        target = next((t for t in texts if t.rect.center.y > 900 and button_text(t.text, '次へ')), None)
        if target or (target := next((t for t in texts if 'タップして' in t.text), None)):
            ops.dispatch(device.click, target.rect.center)

    def _finish_exam(self, label):
        self.rec.log('exam_end', image=device.screenshot(), exam=label)
        self._retry_interrupted = self._retry_comm_error = False
        if self._retry_if_failed(label) or self._retry_interrupted or self._retry_comm_error:
            return
        deadline = time.monotonic() + EXAM_END_LOOP_TIMEOUT
        seen = set()
        for _ in Loop():
            if time.monotonic() > deadline:
                return
            before = device.screenshot()
            if label in ('r1', 'r2') and not seen:
                frame = ops.wait_stable(timeout=EXAM_END_SETTLE).img
                if frame is not None:
                    before = frame
            self._record_round_result(before, label, seen)
            if self._finals_retry(before, label) or self._retry_interrupted or self._retry_comm_error:
                return
            button = tpl('Common.ButtonNext').find(before)
            ending = button is None
            if ending:
                button = tpl('InProduce.TextRechallengeEndProduce').find(before)
                if button is None:
                    return
                if reason := self._end_produce_blocked(label, before):
                    if self._declined_why(label):
                        self._stop('HIF_EXAM_RESULT', reason, tail=STOP_TAIL_WAIT)
                    self._stop('HIF_EXAM_RESULT', reason)
            ops.dispatch(device.click, button.center)
            if ending:
                self.rec.log('exam_failed', exam=label)
                self.s.note(f'{label} 未过线，游戏提示重挑战 / 结束培育')
            ops.wait_change(before, roi=button.rect.xywh, timeout=EXAM_END_SETTLE, use_signature=False)
            ops.wait_stable(timeout=EXAM_END_SETTLE)
            if ending:
                return  # A fading confirmation is no longer a new choice.
