"""本局恢复、结算和活动支给。判据、时序与坐标对照
matto49/hiro-gakumas-hero df0d2ae9 runtime/finish.py (AGPL-3.0-or-later)。

只在所属路线的 drive 中前进。开局、消费、考试成绩和跨段回执始终归原路线。
"""

import logging
from dataclasses import dataclass

from agent.production.loop import resume_rules as rr
from agent.production.runtime import nav, photo_pick
from agent.production.loop.errors import ResumeBlocked
from agent.production.runtime.loop import DONE, STAY, Outcome
from agent.production.vision.textnorm import contains

logger = logging.getLogger(__name__)
END = Outcome('end', '培育结束')
BLANK_TAP = (12, 12)
RESUME_TIMEOUT = 40.
FINISH_TIMEOUT = 180.
UNKNOWN_HOME_S = 8.
COMMU_SKIP_TAP = (225, 1200)
COMMU_RETAP_S = 2.
COMMU_BLIND_BEATS = 4
REGEN_DIALOG_WAIT_S = 60.
REGEN_HOLD_MAX_S = 600.
REGEN_CANCEL_GAP_S = 3.
REGEN_GONE_FRAMES = 3
_RESULT_BUTTONS = ('InProduce.End.ButtonGenerate', 'Produce.SaveMemoPic.ButtonConfirm', 'Common.ButtonIconClose',
                   'InProduce.ButtonNextNoIcon', 'Common.ButtonNext')


def _texts(frame):
    return [row.text.replace(' ', '') for row in frame.texts]


def at_title(texts):
    return any('プロデューサーID' in row for row in texts) and any(
        key in row for row in texts for key in ('Ver.', 'メニュー', 'データ連携', 'BANDAI'))


def leave_title(rt):
    from agent.production.loop import date_change
    from agent.production.produce.ops import ocr_boxes
    from agent.production.vision.classify import classify

    if not date_change.recover_to_home(lambda: rt.screen.shot().img, rt.device.tap, ocr_boxes,
                                      lambda img: classify(img).name == 'home'):
        raise ResumeBlocked('续跑：游戏停在标题页，没能回到首页')


def _in_session(rt, frame, rows):
    from agent.production.vision.classify import classify_scene
    from agent.production.vision.card_move import is_card_move
    from agent.production.vision.memory_result import resembles_result
    from agent.production.runtime.memory_settlement import current

    if current(rt) and resembles_result(frame.texts):
        return True
    scene = classify_scene(frame.img)
    if scene.area == 'produce' or scene.name in ('commu', 'LIVE') or is_card_move(frame.img):
        return True
    if callable(getattr(rt, 'classify', None)):
        label = rt.classify(frame.img).name
        if label.startswith('NIA_') or label == 'HIF_EXAM_BRIEFING':
            return True
        if label == 'TRANSITION':
            # Resume on the same dual-template result as the normal HIF
            # loop. A generic tap prompt alone is not a saved cultivation.
            from agent.production.vision.quick import qualifier_evaluation

            if qualifier_evaluation(frame.img):
                return True
    return all(any(key in line for line in rows) for key in ('審査基準', '合格条件'))


def _before_session(rt, frame, rows):
    """先处理可能被误判为普通培育对话框的错误、课程浮条和登录奖励。"""
    from agent.production.loop import comm_error
    from agent.production.vision.quick import quick_page

    if any(key in line for line in rows for key in comm_error.TITLE_HINTS):
        result = comm_error.handle(frame.boxes, rt.device.tap, sleep=rt.sleep, recheck=lambda: rt.screen.shot().boxes)
        if result is not None:
            return True
    if any('上昇した' in line for line in rows):
        rt.device.tap(360, 640)
        return True
    quick = quick_page(frame.img) or {}
    if quick.get('page') == 'TRANSITION' and (quick.get('fields') or {}).get('kind') == 'login_bonus' and quick.get('tap'):
        rt.device.tap(*quick['tap'])
        return True
    if (bonus := nav._login_bonus_step(frame)) is not None:
        rt.device.tap(*bonus)
        return True
    return False


@dataclass
class _Resume:
    rt: object
    opened: bool = False
    submitted: bool = False
    unknown_since: float | None = None

    def __call__(self, frame):
        from agent.production.vision.ui_templates import box

        rt = self.rt
        button = rr.resume_button(frame.texts) or nav.find(frame, 'Produce.ButtonResume')
        if button is not None:
            nav.tap_match(rt, button)
            self.submitted = True
            return None
        if rr.resume_title(frame.texts):  # 再开框先滑入标题，再露出按钮。
            return None
        if nav.at_home(frame):
            self.unknown_since = None
            if not self.opened:
                rt.device.tap(*box('Produce.BoxProduceOngoing').center)
                self.opened = True
            return None
        if self.submitted:
            return 'resumed'
        rows = _texts(frame)
        if _before_session(rt, frame, rows):
            self.unknown_since = None
            return None
        if _in_session(rt, frame, rows):
            return 'already'
        now = rt.clock()
        if self.unknown_since is None:
            self.unknown_since = now
        elif now - self.unknown_since >= UNKNOWN_HOME_S and not any(contains(line, 'タイトルへ') for line in rows):
            for key in nav.HOME_BUTTONS:
                if (button := nav.find(frame, key)) is not None:
                    nav.tap_match(rt, button)
                    self.unknown_since = now
                    break
        return None


def resume_produce(rt, timeout=RESUME_TIMEOUT, *, drive=None):
    # 数据下载和回首页有自己的恢复预算，不能占用找存档的 40 秒。
    if at_title([row.text for row in rt.screen.shot().texts]):
        leave_title(rt)
    return (drive or rt.drive)(_Resume(rt), timeout, '续跑进培育')


def _story(rt, frame, texts, state):
    from agent.production.runtime import scenes, unread_story
    from agent.production.vision.quick import commu_bar

    if unread_story.is_unread_dialog(texts):
        if scenes.first_run_settings(rt, frame):
            return True
        if unread_story.stopping():
            scenes.unread_confirm(rt)
            return True
        return False
    if not commu_bar(frame.img):
        certificate = any(word in line for line in texts for word in ('TAPで次へ', '選抜試験突破者'))
        if certificate or not unread_story.is_commu(texts):
            state['blind'] = 0
            return False
    now = rt.clock()
    if now - state.get('skip_at', -COMMU_RETAP_S) < COMMU_RETAP_S:
        return True
    if not scenes.commu_skip(rt, frame):
        state['blind'] = state.get('blind', 0) + 1
        fresh = rt.screen.shot()
        if not commu_bar(fresh.img) and not (state['blind'] >= COMMU_BLIND_BEATS and unread_story.is_commu(_texts(fresh))):
            return True
        rt.device.tap(*COMMU_SKIP_TAP)
    state.update(skip_at=now, blind=0)
    return True


def _regen_dialog(rt, f, texts, t):
    """再生成可能消耗券或钻石。等待期间只读，超时只允许可见的取消按钮。"""
    from agent.production.brain import farm
    from agent.production.loop.pause_flag import hold
    from agent.production.runtime.opening import ASSIST_START_TEXT

    if photo_pick.is_memory_result(texts):
        t['guard'] = True
    elif (any(contains(s, ASSIST_START_TEXT) for s in texts) or
          (photo_pick.is_after(texts) and not farm.has_confirm_button(texts) and not any('キャンセル' in s for s in texts))):
        t['guard'] = False
    found, cancel = farm.open_regen_dialog(f.texts, bool(t.get('guard')))
    if not found or photo_pick.is_photo_confirm(texts):
        t['gone'] = t.get('gone', 0) + 1
        if t['gone'] >= REGEN_GONE_FRAMES:
            t.pop('waited', None)
            t.pop('beat', None)
        return False
    t['gone'] = 0
    now = rt.clock()
    if t.get('waited', 0.) < REGEN_DIALOG_WAIT_S and t.get('held', 0.) < REGEN_HOLD_MAX_S:
        t['waited'] = t.get('waited', 0.) + now - t.get('beat', now) + 1.
        with hold():
            rt.sleep(1.)
        t['beat'] = rt.clock()
        t['held'] = t.get('held', 0.) + 1.
    else:
        if cancel is not None and now - t.get('cancelled', -REGEN_CANCEL_GAP_S) >= REGEN_CANCEL_GAP_S:
            rt.device.tap(*cancel)
            t['cancelled'] = rt.clock()
        rt.sleep(.5)
    return True


def _button(frame, labels, *, min_y=0):
    for row in frame.texts:
        if row.text.replace(' ', '').strip().lstrip('→＞>›»➡︎') in labels and row.rect.center.y > min_y:
            return row.rect.center


def _result_target(frame, rows, guarded):
    from agent.production.brain import farm

    for name in _RESULT_BUTTONS:
        if name == 'Produce.SaveMemoPic.ButtonConfirm' and (guarded or farm.is_detail_page(rows)):
            continue
        if (hit := nav.find(frame, name)) is not None:
            return hit.rect.center
    return _button(frame, rr.END_BUTTON_TEXTS, min_y=700) or rr.reward_tap(frame.texts) or BLANK_TAP


class _Settlement:
    def __init__(self, rt, go_home):
        from .memory_settlement import current

        self.rt, self.go_home = rt, go_home
        self.target = None if go_home else current(rt)
        self.story, self.memory = {}, {}
        self.photo = photo_pick.Selection()
        self.progress = ''
        self.settled = False

    def _report(self, message):
        from agent.production.progress import report

        if self.progress != message:
            report(message or '结算收尾回首页')
            self.progress = message

    def _photo_step(self, frame, rows):
        rt = self.rt
        if photo_pick.is_saving(rows):
            self._report('结算：正在保存回忆照片')
            rt.sleep(.5)
            return True
        if self.photo.requested(rows):
            self._report('结算：等待你选择回忆照片')
            if self.photo.observe(rt, frame) in ('unknown', 'user'):
                self.memory['guard'] = True
            return True
        if self.photo.enlarged(rt, frame, rows, blank=BLANK_TAP):
            return True
        if photo_pick.is_photo_confirm(rows):  # 确认框上方仍露出选照片标题。
            self._report('结算：确认保存回忆照片')
            rt.device.tap(*(_button(frame, ('決定',)) or (500, 1157)))
        elif photo_pick.is_photo_page(rows):
            self._report('结算：选择回忆照片')
            rt.device.tap(*(_button(frame, ('次へ',)) or (360, 1157)))
        else:
            self._report('')
            return False
        return True

    def __call__(self, frame):
        from agent.production.runtime.opening import FINALS_START_BUTTON

        rt = self.rt
        home = nav.at_home(frame)
        if self.target and self.target.handle(rt, frame, at_home=home):
            self.settled = True
            return None
        if home:
            logger.info('结算画面已点完，回到首页' if self.settled else '回到首页（没有结算画面要点）')
            return True
        rows = _texts(frame)
        # 剧情台词可能直接提到「本戦へ」，须先排除剧情。
        if _story(rt, frame, rows, self.story):
            return None
        if self.go_home and (point := nav._home_move_ok(frame)) is not None:
            rt.device.tap(*point)
            return None
        # 使用与本战开局相同的按钮模板。漏读开始页文字时也不能把它交给通用「次へ」。
        if any('開始確認' in line or '本戦へ' in line for line in rows) or nav.find(frame, FINALS_START_BUTTON) is not None:
            if not self.go_home:
                return True
            home = nav.find(frame, 'Common.ButtonHome')
            rt.device.tap(*(home.rect.center if home is not None else (85, 1185)))
            return None
        if _regen_dialog(rt, frame, rows, self.memory):
            return None
        if self._photo_step(frame, rows):
            self.settled = True
            return None
        if self.go_home:
            back = nav.home_button(frame) or nav.tower_back(frame)
            if back is not None:
                nav.tap_match(rt, back)
                return None
        rt.device.tap(*_result_target(frame, rows, self.memory.get('guard')))
        self.settled = True
        return None


def finish_produce_end(rt, *, go_home=False, timeout=FINISH_TIMEOUT):
    step = _Settlement(rt, go_home)
    if step.target:
        return step.target.drive(rt, step, timeout, '结算收尾回首页')
    return rt.drive(step, timeout, '结算收尾回首页')


def on_produce_end(rt, f, hit):
    return END if finish_produce_end(rt) is True else STAY


def on_allowance(rt, f, hit):
    if (lock := nav.find(f, 'InProduce.LootboxSliverLock')) is not None:
        nav.tap_match(rt, lock)
        rt.sleep(1.)
    rt.device.tap(*BLANK_TAP)
    return DONE
