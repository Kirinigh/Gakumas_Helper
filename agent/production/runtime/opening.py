"""在一次 Maa 培育任务内完成开局，复用该任务的点击、编成和回执。

界面判据和时间窗口对照 matto49/hiro-gakumas-hero df0d2ae9
runtime/opening.py（AGPL-3.0-or-later，KAA 派生部分 GPL-3.0）。
"""

import re
import logging
from contextlib import nullcontext, contextmanager
from contextvars import ContextVar
from dataclasses import replace, dataclass
from collections.abc import Callable

from agent.production.runtime import nav
from agent.production.loop.errors import ResumeBlocked
from agent.production.runtime.loop import TakeoverInterrupted
from agent.production.runtime.prepare_start import MODE_TIMEOUT, OpeningAP
from agent.production.runtime.prepare_start import set_event_mode as set_event_mode
from agent.production.runtime.prepare_start import read_event_switch as read_event_switch

logger = logging.getLogger(__name__)
STEP_TIMEOUT = 20.
SCENARIO_ORDER = ('Produce.LogoHajime', 'Produce.LogoNia', 'Produce.LogoHif')
HIF_MODES = {'qualify': 'Produce.ButtonHifQualify', 'main': 'Produce.ButtonHifMain'}
IN_PRODUCE_PAGES = ('ACTION_SELECT', 'STUDY', 'OUTING', 'CONSULT', 'SELECT_CARD', 'SELECT_DRINK',
                    'SELECT_PITEM', 'HIF_EXAM_BRIEFING', 'SPECIAL_GUIDANCE', 'PRACTICE', 'HIF_EXAM', 'EXAM')
ASSIST_START_TEXT = 'アシストモードでプロデュース開始'
FINALS_START_BUTTON = 'Produce.ButtonHifFinalsStart'
_START = 'Produce.Step4.ButtonProduceStart'
_INDICATORS = {step: f'Produce.TextStepIndicator{suffix}' for step, suffix in enumerate(('1', '2', '3', '4Or2'), 1)}


@dataclass(frozen=True)
class _Handlers:
    charge: Callable | None = None
    refill_finals: Callable | None = None
    hif_entry: Callable | None = None
    chained_finals: bool = False
    formation_ready: Callable | None = None
    step1: Callable | None = None
    check_main_memory: Callable | None = None
    autofix_support: Callable | None = None
    rental_pick: Callable | None = None
    next_once: Callable | None = None
    next_dispatch: Callable | None = None
    select_set: Callable | None = None
    check_memory_set: Callable | None = None


_handlers = ContextVar('production_opening', default=_Handlers())
_INHERIT = object()


@contextmanager
def bind(*, refill=_INHERIT, **handlers):
    """只在调用者的上下文覆盖指定步骤，退出时恢复外层的本战、编成和补给策略。"""
    from agent.production.loop.ap_refill import refill_scope

    token = _handlers.set(replace(_handlers.get(), **handlers))
    try:
        with nullcontext() if refill is _INHERIT else refill_scope(refill):
            yield
    finally:
        _handlers.reset(token)


def memory_check():
    return _handlers.get().check_main_memory or check_main_memory


def _charge(rt, pos):
    # 所有扣体力动作只交给当前段的事务。回执未决时事务不允许第二次派发。
    submit = _handlers.get().charge
    if submit is None:
        raise ResumeBlocked('未绑定本段培育开始回执')
    # 设备检查会刷新过期帧。事务必须在检查后读取报价并重验同一坐标。
    guarded = getattr(rt.device, 'tap_with_receipt', None)
    if guarded is not None:
        return guarded(*pos, submit)
    return submit(*pos, dispatch=rt.device.tap)


def start_button(frame):
    # The DMM start label can be a few pixels outside its fixed crop.
    return nav.find(frame, _START) or nav.find(frame, _START, region=(238, 1048, 247, 60))


def _shown(frame, name):
    return (start_button(frame) if name == _START else nav.find(frame, name)) is not None


def _on_step(frame, step):
    return _shown(frame, _INDICATORS[step])


def _in_produce(rt, frame):
    return rt.classify(frame.img).name in IN_PRODUCE_PAGES


def _label(frame, word, *, min_y=-1):
    return next((row for row in frame.texts if word in row.text and row.rect.center.y > min_y), None)


def at_produce_scenario(frame):
    return (any(_shown(frame, logo) for logo in SCENARIO_ORDER) and not _shown(frame, 'Produce.BreakProduceDialog.Title')
            and not _shown(frame, 'Produce.ButtonResume'))


def enter_produce(rt, *, new, timeout=40.):
    from agent.production.vision.ui_templates import box

    nav.goto_home(rt)

    def enter(frame):
        if _shown(frame, 'Produce.BreakProduceDialog.Title'):
            if cancel := _label(frame, 'キャンセル'):
                rt.device.tap(*cancel.rect.center)
            raise ResumeBlocked('其他端末有进行中的培育，未破弃存档，不自动新开')
        if _shown(frame, 'Produce.ButtonResume'):
            if new:
                raise ResumeBlocked('本机有进行中的培育，请使用「继续存档」')
            return 'resume'
        if any(_shown(frame, logo) for logo in SCENARIO_ORDER):
            return 'new'
        if nav.at_home(frame):
            rt.device.tap(*box('Produce.BoxProduceOngoing').center)
        return None

    return rt.drive(enter, timeout, '进入培育入口')


def select_scenario(rt, logo, timeout=30.):
    from agent.production.vision.ui_templates import point

    target = SCENARIO_ORDER.index(logo)
    sent_from = None
    next_try = 0.

    def move(frame):
        nonlocal sent_from, next_try
        page = next((i for i, key in enumerate(SCENARIO_ORDER) if _shown(frame, key)), None)
        if page == target:
            return True
        if page is None or page == sent_from and rt.clock() < next_try:
            return None
        sent_from, next_try = page, rt.clock() + 4
        rt.device.tap(*point('Produce.PointPrev' if page > target else 'Produce.PointNext'))
        return None

    rt.drive(move, timeout, f'切换剧本至 {logo}')


def select_hif(rt, timeout=30.):
    select_scenario(rt, 'Produce.LogoHif', timeout)


def _normal(text):
    return text.replace(' ', '').replace('戰', '戦').replace('ヘ', 'へ')


def _finals_button(frame):
    if (button := nav.find(frame, FINALS_START_BUTTON)) is not None:
        return tuple(button.rect.center)
    return next((tuple(t.rect.center) for t in frame.texts if '本戦' in _normal(t.text) and t.rect.center.y > 1000), None)


def _finals_start(frame):
    if _shown(frame, FINALS_START_BUTTON):
        return True
    return (any('開始確認' in _normal(t.text) for t in frame.texts)
            and any('本戦' in _normal(t.text) and t.rect.center.y > 1000 for t in frame.texts))


def on_finals_step1(frame):
    return _on_step(frame, 1) and any('選抜試験メモリ' in _normal(t.text) for t in frame.texts)


def on_start_confirm(frame):
    return _finals_start(frame) or (_on_step(frame, 4) and any(
        re.match(r'^2\.?開始確認', _normal(t.text)) and t.rect.center.y < 90 for t in frame.texts))


def on_finals_page(frame):
    return on_start_confirm(frame) or on_finals_step1(frame)


def choose_mode(rt, mode, *, extra_ap=None, timeout=MODE_TIMEOUT):
    key = HIF_MODES[mode]
    ap = OpeningAP(extra_ap if extra_ap is not None else (20 if mode == 'qualify' else 0))

    def choose(frame):
        if _shown(frame, 'Produce.Step1.ButtonNext') or _on_step(frame, 1):
            return True
        if mode == 'main':
            if _finals_start(frame):
                return True
            if _in_produce(rt, frame):
                return 'started'
        if not ap.handle(rt, frame) and (button := nav.find(frame, key)) is not None:
            nav.tap_match(rt, button)
        return None

    return rt.drive(choose, timeout, f'进入 H.I.F {mode}')


def _text_boxes(frame):
    return [(row.text, tuple(map(int, row.rect))) for row in frame.texts]


def idol_selected(frame, skin_id):
    from agent.production.vision import idols
    from agent.production.produce import idol_select
    from agent.production.vision.ui_templates import box

    if idol_select.has_image(skin_id):
        left, top, right, bottom = box('Produce.BoxSelectedIdol')
        found = idols.query(frame.img[top:bottom, left:right], threshold=20)
        if found and idol_select.card_key(found[0]) == idol_select.card_key(skin_id):
            return not idol_select.selected_name_contradicts(_text_boxes(frame), skin_id)
    return idol_select.selected_by_name(_text_boxes(frame), skin_id)


def _close_dialog(rt, frame):
    if (close := nav.find(frame, 'Common.ButtonIconClose')) is not None:
        nav.tap_match(rt, close)
    elif row := next((t for t in frame.texts if 'キャンセル' in t.text or '閉じる' in t.text), None):
        rt.device.tap(*row.rect.center)


def select_idol(rt, skin_id, *, by_name=False):
    from agent.production.produce import idol_select, card_search_filter

    if not by_name and card_search_filter.enabled('idol'):
        try:
            if card_search_filter.apply_idol(rt, skin_id) and idol_selected(rt.screen.shot(), skin_id):
                return
        except card_search_filter.SearchFilterError as error:
            raise ResumeBlocked(f'头像筛选未完成。{error}') from error

    def show(frame):
        if _shown(frame, 'Produce.IdolOverview.ButtonConfirm'):
            return True
        if _shown(frame, 'Common.ButtonConfirmNoIcon'):
            if _shown(frame, 'Produce.TextAnotherIdolAvailableDialog'):
                _close_dialog(rt, frame)
        elif (button := nav.find(frame, 'Produce.ButtonPIdolOverview')) is not None:
            nav.tap_match(rt, button)
        return None

    rt.drive(show, STEP_TIMEOUT, '打开偶像一览')
    target = idol_select.locate(skin_id, shoot=lambda: rt.screen.shot().img,
                                swipe=lambda a, b, c, d, duration: rt.device.swipe(a, b, c, d, duration=duration),
                                ocr=lambda: _text_boxes(rt.screen.shot()), tap=rt.device.tap, sleep=rt.sleep,
                                by_name=by_name, learned=idol_select.load_learned())
    if target is None:
        raise ResumeBlocked(f'偶像一览未找到 {skin_id}')
    submitted = None

    def confirm(frame):
        nonlocal submitted
        if _on_step(frame, 1):
            return True
        button = nav.find(frame, 'Common.ButtonConfirmNoIcon')
        if button is None:
            return None
        if submitted is None:
            rt.device.tap(*target.center)
            rt.sleep(.3)
        elif not _shown(frame, 'Produce.IdolOverview.ButtonConfirm') or rt.clock() < submitted + 2:
            return None
        nav.tap_match(rt, button)
        submitted = rt.clock()
        return None

    rt.drive(confirm, STEP_TIMEOUT, '确认偶像')


def _settled(rt, frame, skin_id):
    for _ in range(2):
        if idol_selected(frame, skin_id):
            return True
        rt.sleep(.6)
        frame = rt.screen.shot()
    return idol_selected(frame, skin_id)


def pick_idol(rt, frame, skin_id):
    for attempt in range(5):
        if _settled(rt, frame, skin_id):
            return
        select_idol(rt, skin_id, by_name=attempt > 0)
        frame = rt.screen.shot()
    raise ResumeBlocked(f'偶像一览已选 5 次，仍无法确认选中 {skin_id}')


def step1_next_disabled(img):
    from agent.production.vision.ui_templates import tpl, primary_button_enabled

    target = tpl('Produce.Step1.ButtonNext').find(img)
    return target is not None and primary_button_enabled(img, target) is False


def _selected_title(frame):
    return tuple(row.text for row in frame.texts if row.rect.center.y < 200 and row.rect.center.x > 300
                 and len(row.text) > 1 and ('[' in row.text or '【' in row.text or len(row.text) <= 6))


def pick_finals_idol(rt, frame, skin_id):
    """本战只能移动偶像轮播，不通过选拔一览去更换回忆。"""
    deadline = rt.clock() + 5
    while not idol_selected(frame, skin_id):
        if rt.clock() >= deadline:
            break
        rt.sleep(.5)
        frame = rt.screen.shot()
    else:
        return
    closed = 0
    for side in ((380, 860), (86, 860)):
        previous, unchanged = _selected_title(frame), 0
        for _ in range(12):
            if (_shown(frame, 'Produce.TextAnotherIdolAvailableDialog') or
                    _shown(frame, 'Common.ButtonIconClose') and _shown(frame, 'Common.ButtonConfirmNoIcon')):
                if closed >= 3:
                    raise ResumeBlocked('本战选人弹窗仍未关闭，未开局')
                _close_dialog(rt, frame)
                closed += 1
                rt.sleep(1.)
                frame = rt.screen.shot()
                continue
            if not _on_step(frame, 1) and not any(_normal(t.text).startswith('1.アイドル') and t.rect.center.y < 110 for t in frame.texts):
                raise ResumeBlocked('切换本战偶像时已离开第 1 步')
            rt.device.tap(*side)
            rt.sleep(1.)
            frame = rt.screen.shot()
            if _settled(rt, frame, skin_id):
                rt.sleep(.8)
                if idol_selected(rt.screen.shot(), skin_id):
                    deadline = rt.clock() + 4
                    while step1_next_disabled(rt.screen.shot().img):
                        if rt.clock() >= deadline:
                            raise ResumeBlocked(f'本战选中 {skin_id} 后「次へ」仍为灰色')
                        rt.sleep(.5)
                    return
            if seen := _selected_title(frame):
                unchanged = unchanged + 1 if previous == seen else 0
                previous = seen
                if unchanged >= 3:
                    break
    raise ResumeBlocked(f'本战轮播找不到 {skin_id}，未开局')


def _tap_next_once(rt, frame, indicator, match, step):
    """动画期间下一页的同一位置可能正是开始按钮，只接受当前步骤的点位。"""
    if not _shown(frame, indicator):
        return False
    if not hasattr(rt, '_next_tap_at'):
        rt._next_tap_at = {}
    now = rt.clock()
    if now - rt._next_tap_at.get(step, -float('inf')) < 5:
        return False
    # Only bind the frame check to a dispatch that passed the step and time checks.
    dispatch = _handlers.get().next_dispatch or nav.tap_match
    dispatch(rt, match)
    rt._next_tap_at[step] = now
    return True


def _tap_step1_next(rt, frame):
    if _on_step(frame, 1) and (button := nav.find(frame, 'Produce.Step1.ButtonNext')) is not None:
        return _tap_next_once(rt, frame, _INDICATORS[1], button, 1)
    return False


def _wait_step(rt, step):
    return rt.drive(lambda frame: frame if _on_step(frame, step) else None, STEP_TIMEOUT, f'等第 {step} 步')


def step1(rt, skin_id, *, scope=None):
    from agent.production.state import idol_locks

    pick_idol(rt, _wait_step(rt, 1), skin_id)
    waiting = dim = last = None

    def advance(frame):
        nonlocal waiting, dim, last
        if _on_step(frame, 2) or _on_step(frame, 4):
            if scope:
                idol_locks.clear(skin_id, scope)
            return True
        dialog = frame.dialog if frame.has_dialog else None
        if dialog and ('アイドル変更' in (dialog.get('title') or '') or '切り替えますか' in (dialog.get('body') or '')):
            if keep := _label(frame, '切り替えない', min_y=1080):
                rt.device.tap(*keep.rect.center)
                waiting = dim = last = None
            elif waiting is None:
                waiting = rt.clock()
            elif rt.clock() - waiting >= 4:
                raise ResumeBlocked('偶像变更弹窗未找到「切り替えない」，未开局')
            return None
        if _on_step(frame, 1) and step1_next_disabled(frame.img):
            now = rt.clock()
            if last is None or now - last > 2.5:
                dim = now
            last = now
            if now - dim >= 4:
                if scope:
                    idol_locks.record(skin_id, scope)
                raise ResumeBlocked(f'第 1 步「次へ」持续为灰色，{skin_id} 在本模式锁定')
            return None
        dim = last = None
        _tap_step1_next(rt, frame)
        return None

    rt.drive(advance, STEP_TIMEOUT, '确认偶像并进入支援卡编成')


def _select_set(rt, step, number):
    from agent.production.produce import prep_steps

    _wait_step(rt, step)
    kind = '支援卡' if step == 2 else '回忆'

    def shoot():
        return rt.screen.shot().img

    def select():
        if number is None:
            raise ResumeBlocked(f'缺少{kind}编成号，未开局')
        return prep_steps.select_set(number, shoot=shoot, tap=rt.device.tap, sleep=rt.sleep, clock=rt.clock)

    select_set = _handlers.get().select_set
    selected = select_set(rt, step, number, select) if select_set is not None else select()
    if not selected:
        raise ResumeBlocked(f'{kind}编成未能切换至 {number} 号')
    return shoot


def _next_enabled(frame, key):
    from agent.production.vision.ui_templates import find_enabled

    return find_enabled(key, frame.img)


def _home_after_rental_failure(rt):
    try:
        nav.goto_home(rt)
    except (ResumeBlocked, TakeoverInterrupted) as error:
        logger.warning('租借失败，回首页未完成。%s', error)


def _rental_failure(rt, number, plan, attr):
    from agent.production.produce import rental

    details = rental.last_failure() or {}
    wanted = ((plan or {}).get('support') or {}).get('rental') or {}
    name = wanted.get('name') or wanted.get('attr') or attr
    reason = {
        'refind_failed': '未能重新定位目标卡',
        'decide_failed': '确认后列表未关闭',
        'mismatch': '目标卡与培育方案不一致',
    }.get(details.get('reason'), f"刷新 {details.get('refreshes') or 0} 次，未找到{name or '可用'}支援卡")
    _home_after_rental_failure(rt)
    raise ResumeBlocked(f'支援卡编成 {number} 租借失败，{reason}。未消耗体力')


def _advance_formation(rt, frame, button, step):
    if button is not None:
        advance = _handlers.get().next_once or _tap_next_once
        advance(rt, frame, _INDICATORS[step], button, step)


def step2(rt, *, set_no, plan=None, rental_attr=None, main_attr=None):
    from agent.production.produce import formation_steps
    from agent.production.produce.formation_writer import Device

    shoot = _select_set(rt, 2, set_no)

    def swipe(x1, y1, x2, y2, duration=None, hold=None):
        return rt.device.swipe(x1, y1, x2, y2, duration=.3 if duration is None else duration,
                               hold=0. if hold is None else hold)

    handlers = _handlers.get()
    arena = getattr(getattr(rt, 'raw_device', None), 'arena_training', None)
    manual = arena and not ((plan or {}).get('support') or {}).get('own')
    write = handlers.autofix_support or formation_steps.autofix_support
    if not manual:
        write(Device(shoot=shoot, click=rt.device.tap, swipe=swipe, sleep=rt.sleep), plan)
    formation_steps.check_support(shoot(), plan, set_no, shoot=shoot, sleep=rt.sleep)
    key = 'Produce.Step2.ButtonNext'
    if _next_enabled(rt.screen.shot(), key) is None:
        if manual:
            raise ResumeBlocked('竞技场练卡：请先手动选好支援与租借，未改动编成。')
        pick = handlers.rental_pick or formation_steps.rental_pick
        if not pick(plan, rental_attr, main_attr):
            _rental_failure(rt, set_no, plan, rental_attr or main_attr)
    if arena:
        from agent.route.arena_support import confirm_team

        confirm_team(rt, arena)

    def advance(frame):
        if _on_step(frame, 3):
            return True
        if _shown(frame, 'Produce.TextRentAvailable') and any(
                'メモリー' in row.text and 800 < row.rect.center.y < 1100 for row in frame.texts):
            # 过渡帧多点到回忆页时，先取消提示，再交第 3 步核对。
            if cancel := _label(frame, 'キャンセル', min_y=1080):
                rt.device.tap(*cancel.rect.center)
                return True
        else:
            _advance_formation(rt, frame, _next_enabled(frame, key), 2)
        return None

    rt.drive(advance, STEP_TIMEOUT, '支援卡确认后进入回忆编成')


def step3(rt, *, set_no, plan=None):
    from agent.production.produce import formation_steps

    shoot = _select_set(rt, 3, set_no)
    check = _handlers.get().check_memory_set or formation_steps.check_memory_set
    check(shoot(), plan, set_no, shoot=shoot, sleep=rt.sleep)
    count = len(((plan or {}).get('memory') or {}).get('chosen') or ())

    def advance(frame):
        if _on_step(frame, 4):
            return True
        if frame.has_dialog and 'メモリー編成確認' in ((frame.dialog or {}).get('title') or ''):
            partial = 0 < count < 4
            if choice := _label(frame, '完了する' if partial else 'キャンセル', min_y=1080):
                rt.device.tap(*choice.rect.center)
            if not partial:
                raise ResumeBlocked('回忆编成存在计划外的空位，未开局')
        elif _shown(frame, 'Produce.TextRentAvailable'):
            if (button := nav.find(frame, 'Produce.RentAvailableConfirmButton')) is not None:
                nav.tap_match(rt, button)
        else:
            _advance_formation(rt, frame, nav.find(frame, 'Produce.Step3.ButtonNext'), 3)
        return None

    rt.drive(advance, STEP_TIMEOUT, '回忆确认后进入开局确认')


def _on_use_row(frame, match):
    """Hiro 的加成勾选框紧挨同一行的「使う」，选拔和本战的行高不同。"""
    x, y = match.rect.center
    return any('使' in row.text and abs(row.rect.center.y - y) <= 15 and 0 < row.rect.center.x - x < 70
               for row in frame.texts)


def _use_checkbox(frame, key):
    target = nav.find(frame, key, threshold=.6)
    if target is None or _on_use_row(frame, target):
        return target
    # A footer icon can outrank the tick. Search the same frame for the labelled row.
    from agent.production.vision.ui_templates import tpl

    return next((m for m in tpl(key).find_all(frame.img, threshold=.6) if _on_use_row(frame, m)), None)


def _set_checkbox(rt, key, want):
    from agent.production.vision.ui_templates import checkbox_checked

    if want is None:
        return
    for attempt in range(3):
        if attempt:
            rt.sleep(.3)
        frame = rt.screen.shot()
        if any('使' in row.text for row in frame.texts):
            break
    else:
        raise ResumeBlocked('加成栏读不到「使う」，未点开始')
    target = _use_checkbox(frame, key)
    if target is None:
        return
    checked = checkbox_checked(frame.img, target)
    if checked is None or checked == want:
        return
    class Changed(Exception):
        pass

    refreshed = False

    def current_target(x, y):
        nonlocal refreshed
        fresh = rt.screen.frame
        if fresh is frame:
            return
        refreshed = True
        current = _use_checkbox(fresh, key)
        if (fresh.has_dialog or current is None or current.rect.center != (x, y)
                or checkbox_checked(fresh.img, current) != checked):
            raise Changed

    guard = getattr(rt.device, 'check_plain_taps', None)
    for _ in range(2):
        try:
            with guard(current_target) if guard else nullcontext():
                nav.tap_match(rt, target)
        except Changed:
            return refreshed
        for _ in range(10):
            rt.sleep(.3)
            frame = rt.screen.shot()
            if _on_step(frame, 4) and checkbox_checked(frame.img, target) == want:
                return refreshed
        if not _on_step(frame, 4):
            raise ResumeBlocked(f'切换加成项 {key} 后已离开开始确认页，未点开始')
    raise ResumeBlocked(f'加成项 {key} 两次切换后仍与设置不一致，未点开始')


def step4(rt, *, note_boost=False, pt_boost=False):
    from agent.production.vision.ui_templates import checkbox_checked

    _wait_step(rt, 4)
    ready = 0

    def panel(frame):
        nonlocal ready
        labels = ('衣装', '獲得量', 'アイテム')
        count = sum(any(name in row.text for row in frame.texts) for name in labels)
        ready = ready + 1 if count >= 2 else 0
        return True if ready >= 2 else None

    rt.drive(panel, 8., '等第 4 步加成栏画完')
    settings = (('Produce.Step4.CheckboxNoteBoost', note_boost), ('Produce.Step4.CheckboxPtBoost', pt_boost))
    refreshed = False
    for key, want in settings:
        refreshed = _set_checkbox(rt, key, want) or refreshed
    if refreshed:
        # A guard refresh can expose a newly checked consumable in the other slot.
        # Reuse its frame. An unread or absent checkbox still needs no action.
        for key, want in settings:
            frame = rt.screen.frame
            if want is False and not frame.has_dialog and _on_step(frame, 4):
                target = _use_checkbox(frame, key)
                if target is not None and checkbox_checked(frame.img, target) is True:
                    _set_checkbox(rt, key, False)


def check_main_memory(rt, expect):
    if not expect:
        return
    from agent.production.produce import memory_select

    def shoot():
        return rt.screen.shot().img

    if memory_select.memory_missing_on_page(expect, shoot=shoot, sleep=rt.sleep):
        memory_select.select_memory(expect, shoot=shoot, sleep=rt.sleep, click=rt.device.tap,
                                    swipe=lambda x, y, x2, y2, d=.3: rt.device.swipe(x, y, x2, y2, duration=d))
        missing = memory_select.memory_missing_on_page(expect, shoot=shoot, sleep=rt.sleep)
        if missing:
            raise memory_select.MemoryMismatch(f'选拔回忆不符，确认页未找到 {missing}')


def check_arena_assist(rt, frame):
    """Assisted qualifying saves force assisted finals, which have no Stage memory."""
    if not getattr(getattr(rt, 'raw_device', None), 'arena_training', None):
        return
    words = [_normal(t.text) for t in frame.texts]
    if any(ASSIST_START_TEXT in word or ('アシストモード' in word and
           any(tag in word.upper() for tag in ('ON', '適用中', '有効'))) for word in words):
        raise ResumeBlocked('竞技场练卡：辅助模式的本战回忆没有舞台信息，请使用非辅助选拔存档。')


def _assist_start_dialog(frame):
    from agent.production.vision.textnorm import contains

    if not any(contains(_normal(row.text), ASSIST_START_TEXT) for row in frame.texts):
        return None
    for name in ('Common.ButtonConfirm', 'Common.ButtonConfirmNoIcon'):
        if (button := nav.find(frame, name)) is not None:
            return tuple(button.rect.center)
    return next((tuple(row.rect.center) for row in frame.texts if _normal(row.text) == '決定'), None)


def _confirm_assist_start(rt):
    deadline = rt.clock() + 10
    attempts = 0
    while rt.clock() < deadline:
        frame, handled = rt.tick()
        if handled is None:
            check_arena_assist(rt, frame)
            if choice := _assist_start_dialog(frame):
                if getattr(getattr(rt, 'raw_device', None), 'arena_training', None):
                    raise ResumeBlocked('竞技场练卡：辅助模式不生成舞台信息，未确认本战。')
                if attempts == 3:
                    raise ResumeBlocked('本战辅助模式弹窗已确认 3 次，仍未关闭')
                rt.device.tap(*choice)
                attempts += 1
                rt.sleep(2.5)
                continue
            if _in_produce(rt, frame):
                return
        rt.sleep(.3)


def finals_ap_prompt(rt, frame):
    """A remaining template after entry is not a refusal of the recorded start."""
    if nav.find(frame, 'Produce.TextAPInsufficient') is None:
        return False
    if any('不足' in row.text or '回復する' in row.text for row in frame.texts):
        return True
    if not _finals_start(frame) and (any(re.search(r'\d+日目$', _normal(row.text)) for row in frame.texts)
                                     or _in_produce(rt, frame)):
        return False
    return True


def _press_finals_start(rt):
    submitted = False

    def press(frame):
        nonlocal submitted
        # A chained qualifier can land directly on this page, bypassing
        # choose_mode. Its first tap can open AP不足 instead of starting.
        if submitted and finals_ap_prompt(rt, frame):
            return frame
        if not _finals_start(frame):
            return True
        if target := _finals_button(frame):
            if not submitted:
                _charge(rt, target)
                submitted = True
            rt.sleep(1.5)
        return None

    while (result := rt.drive(press, STEP_TIMEOUT, '开始 H.I.F 本战')) is not True:
        refill = _handlers.get().refill_finals
        if refill is None or not refill(rt, result):
            raise ResumeBlocked('本战 AP 不足，未开始培育。')
        submitted = False
    _confirm_assist_start(rt)
    return True


def _finals_page(rt, frame):
    if _finals_start(frame):
        return 'finals'
    if _on_step(frame, 4):
        return 'confirm'
    if _in_produce(rt, frame):
        return 'started'
    return None


def _prepare_main(rt, idol, expect, note, pt):
    def identify(frame):
        if _finals_page(rt, frame):
            return True
        return frame if _on_step(frame, 1) else None

    def advance(frame):
        page = _finals_page(rt, frame)
        if not page:
            _tap_step1_next(rt, frame)
        return page

    if idol:
        chosen = rt.drive(identify, STEP_TIMEOUT, '核对本战选中的偶像')
        if chosen is not True:
            pick_finals_idol(rt, chosen, idol)
    page = rt.drive(advance, STEP_TIMEOUT, '进入本战开局确认')
    if page == 'started':
        return True
    memory_check()(rt, expect)
    if page == 'finals':
        if note is not None or pt is not None:
            step4(rt, note_boost=bool(note), pt_boost=bool(pt))
        return _press_finals_start(rt)
    return False


def prepare(rt, mode, *, idol, support_set=None, memory_set=None, plan=None, rental_attr=None, main_attr=None,
            expect_memory=(), note_boost=None, pt_boost=None, scope=None):
    """普通编成停在开始页。本战已在进行中或经专用按钮开始时，返回 True。"""
    first = 1
    finals = mode == 'main'
    while True:
        try:
            with getattr(rt, 'step_scope', nullcontext)():
                if finals:
                    if _prepare_main(rt, idol if first == 1 else None, expect_memory, note_boost, pt_boost):
                        return True
                else:
                    if first == 1:
                        (_handlers.get().step1 or step1)(rt, idol, scope=scope)
                    if first <= 2:
                        step2(rt, set_no=support_set, plan=plan, rental_attr=rental_attr, main_attr=main_attr)
                    if first <= 3:
                        step3(rt, set_no=memory_set, plan=plan)
                        if (ready := _handlers.get().formation_ready) is not None:
                            ready()
                step4(rt, note_boost=bool(note_boost), pt_boost=bool(pt_boost))
                return False
        except TakeoverInterrupted:
            # 接管后只从当前画面承认的步骤接续。已确认的步骤不能重写或重选。
            frame = rt.screen.shot()
            if finals and _finals_start(frame):
                first = 4
                continue
            first = next((i for i in ((1, 4) if finals else (1, 2, 3, 4)) if _on_step(frame, i)), None)
            if first is None:
                if _in_produce(rt, frame):
                    if finals:
                        return True
                    raise ResumeBlocked('接管后培育已开始，请使用「继续存档」') from None
                raise ResumeBlocked('接管后未找到开局编成或开始确认页') from None


def start(rt, timeout=STEP_TIMEOUT):
    """离开开始确认页后，处理跳过交流的选项和确认按钮。"""
    submitted = False

    def press(frame):
        nonlocal submitted
        target = start_button(frame)
        if target is None:
            return True if submitted else None
        if not submitted:
            _charge(rt, target.rect.center)
            submitted = True
        return None

    rt.drive(press, timeout, '开始培育')
    deadline = rt.clock() + 5
    while rt.clock() < deadline:
        frame, handled = rt.tick()
        if handled is None and not _shown(frame, _START):
            check_arena_assist(rt, frame)
            radio = nav.find(frame, 'Produce.RadioTextSkipCommu')
            if radio is not None:
                nav.tap_match(rt, radio)
            if (button := nav.find(frame, 'Common.ButtonConfirmNoIcon')) is not None:
                nav.tap_match(rt, button)
        rt.sleep(.3)


def _scenario(rt, mode, difficulty, event):
    from agent.production.runtime import nia_sample

    if not at_produce_scenario(rt.screen.shot()) and enter_produce(rt, new=True) != 'new':
        raise ResumeBlocked('未进入剧本选择页')
    words = None
    if mode == 'hajime':
        from agent.production.runtime import hajime

        words = hajime.DIFFICULTY_WORDS[difficulty]
    select_scenario(rt, 'Produce.LogoHajime' if mode == 'hajime' else 'Produce.LogoNia')
    nia_sample.choose_difficulty(rt, difficulty, words=words, mode=mode, event=event, set_event=True)


def at_finals_entry(rt):
    """The chained entry has already located the finals page. Prepare still reads current targets."""
    return _handlers.get().chained_finals or on_finals_page(rt.screen.shot())


def _hif(rt, mode, event, extra_ap):
    entry = _handlers.get().hif_entry
    if entry is not None:
        return entry(rt, mode, event=event, extra_ap=extra_ap)
    if mode == 'main' and at_finals_entry(rt):
        return None
    if enter_produce(rt, new=True) != 'new':
        raise ResumeBlocked('未进入剧本选择页')
    select_hif(rt)
    event_on = set_event_mode(rt, event)
    try:
        return choose_mode(rt, mode, extra_ap=extra_ap)
    except ResumeBlocked as error:
        if mode == 'main' and event_on and '没完成' in str(error):
            raise ResumeBlocked(f'{error}。活动模式本战需要活动模式下的选拔回忆') from error
        raise


@contextmanager
def _opening_notes(rt):
    """只记录 HIF 已观察的动作前画面，由本次任务的保存策略决定是否留图。"""
    session = getattr(rt, 'session', None)
    if session is None or not hasattr(rt.device, 'on_tap'):
        yield
        return
    previous = rt.device.on_tap

    def note(x, y):
        frame = rt.screen.frame
        if frame is not None and frame.img is not None:
            saved = session.trace.save_frame(session.trace.next_seq(), frame.img)
            session.note(f'开局点击 ({x}, {y})（帧 {saved}）')

    rt.device.on_tap = note
    try:
        yield
    finally:
        rt.device.on_tap = previous


def new_produce(rt, mode, *, difficulty=None, event=None, extra_ap=None, **prep):
    """外层已核实新局授权。已在剧本页的初和 NIA、已到本战确认的 HIF 均原地接续。"""
    with _opening_notes(rt) if mode in HIF_MODES else nullcontext():
        if mode in ('hajime', 'nia'):
            _scenario(rt, mode, difficulty, event)
            stage, scope = 'qualify', f'{mode}:{difficulty}'
        elif mode in HIF_MODES:
            if _hif(rt, mode, event, extra_ap) == 'started':
                return
            stage, scope = mode, 'hif'
        else:
            raise ValueError(f'未知培育模式 {mode}')
        if not prepare(rt, stage, scope=scope, **prep):
            start(rt)
