"""Attach Maa's actual AP dispatch receipt to Hiro's original mode opening."""

import re
import unicodedata
from contextlib import ExitStack

from agent.live_decision.hiro_runtime import hiro_module

from .hiro_cultivation import _replace


def at_produce_scenario(frame):
    opening = hiro_module('runtime.opening')
    find = opening.nav.find
    return (any(find(frame, logo) is not None for logo in opening.LOGOS)
            and find(frame, 'Produce.BreakProduceDialog.Title') is None
            and find(frame, 'Produce.ButtonResume') is None)


def _ap_prices(rows):
    prices = set()
    for row in rows:
        if not 1035 <= row.rect.center.y <= 1190:
            continue
        text = ''.join(unicodedata.normalize('NFKC', row.text).split())
        if match := re.fullmatch(r'(\d{1,3})→(\d{1,3})', text):
            prices.add(tuple(map(int, match.groups())))
    return prices


def start_ap_quote(frame, cost):
    prices = _ap_prices(frame.texts)
    if not prices:
        # Whole-frame OCR can join the AP icon to the price. Re-read the same pixels.
        prices = _ap_prices(hiro_module('vision.ocr').screen_texts(frame.img, (0, 1035, frame.img.shape[1], 155)))
    if len(prices) != 1:
        raise ValueError('Hiro opening AP quote is unreadable')
    before, after = prices.pop()
    if before - after != cost:
        raise ValueError('Hiro opening AP quote differs from the selected mode')
    return dict(before=before, after=after, cost=cost)


def formation_opening_options(formation, plan):
    options = dict(formation, plan=plan)
    if plan is not None:
        for kind in ('support', 'memory'):
            if (number := (plan.get(kind) or {}).get('set')) is not None:
                options[f'{kind}_set'] = number
        if (attribute := plan.get('main_attr')) is not None:
            options.update(main_attr=attribute, rental_attr=attribute)
    return options


_NORMAL = 'Produce.Step4.ButtonProduceStart'
_FINALS = 'Produce.ButtonHifFinalsStart'
_INDICATOR = 'Produce.TextStepIndicator4Or2'
_START_REGION = (238, 1048, 247, 60)  # ±12 px about the 223x36 DMM label, never change the pack threshold.


def _unique_start(frame, name):
    ui = hiro_module('vision.ui_templates')
    hits = ui.tpl(name).find_all(frame.img, region=_START_REGION if name == _NORMAL else None)
    return hits[0] if len(hits) == 1 else None


def _price_on_button(rows):
    """Join only horizontally adjacent fragments on the same AP line, retaining the arrow."""
    atoms = []
    for row in rows:
        x, y = row.rect.center
        if not (175 <= x <= 545 and 1035 <= y <= 1190 and .8 <= row.conf <= 1):
            continue
        token = ''.join(unicodedata.normalize('NFKC', row.text).split()).upper()
        if re.fullmatch(r'(?:AP)?[0-9→]+', token):
            atoms.append((row.rect.x1, row.rect.x2, y, token))
    prices = []
    atoms.sort()
    for i, (left, right, y, text) in enumerate(atoms):
        for j in range(i, min(i + 3, len(atoms))):
            if j != i:
                start, end, cy, fragment = atoms[j]
                if abs(y - cy) > 8 or not -2 <= start - right <= 18:
                    break
                text, right = text + fragment, end
            match = re.fullmatch(r'(?:AP)?([0-9]{1,3})→([0-9]{1,3})', text)
            if match and left >= 150 and right <= 570:
                prices.append(tuple(map(int, match.groups())))
    return prices


def _package_price(frame, cost):
    full = _ap_prices(frame.texts)
    prices = _price_on_button(frame.texts)
    if not prices:
        prices = _price_on_button(hiro_module('vision.ocr').screen_texts(frame.img, (150, 1035, 420, 155)))
    if len(prices) != 1 or full - set(prices):
        raise ValueError('HIF 开局：无法核实唯一的 AP 报价，未提交 AP。')
    before, after = prices[0]
    if before - after != cost:
        raise ValueError('HIF 开局：AP 扣除量与当前剧本不符，未提交 AP。')
    return dict(before=before, after=after, cost=cost)


def _matches_memory(frame, memory):
    """Use the three original confirmation columns; never swap or concatenate fields."""
    from .prestart_memory import _CONFIRM_COLUMNS, _number

    for value, (left, right) in zip(memory, _CONFIRM_COLUMNS, strict=True):
        def read(rows):
            return [n for row in rows if left <= row.rect.center.x < right and 470 <= row.rect.center.y <= 520
                    and .8 <= row.conf <= 1 and (n := _number(row.text)) is not None]

        values = read(frame.texts)
        if not values:
            values = read(hiro_module('vision.ocr').screen_texts(frame.img, (left, 475, right - left, 35), scale=3.))
        if values != [int(value)]:
            return False
    return True


def _package_evidence(frame, mode, name, formation, cost, memory):
    """Validate the actual visible charge screen. Return no button while the page is arriving."""
    from .hif_preselect import verify_start_items

    opening = hiro_module('runtime.opening')
    ui = hiro_module('vision.ui_templates')
    if (frame.img.shape != (1280, 720, 3) or frame.has_dialog
            or opening.nav.find(frame, 'Produce.TextAPInsufficient') is not None):
        raise ValueError('HIF 开局：画面、弹窗或体力状态异常，未提交 AP。')
    if mode == 'qualify' and opening._finals_start(frame):
        raise ValueError('HIF 开局：当前是本战确认页，未提交选拔 AP。')
    target = _unique_start(frame, name)
    if target is None or ui.primary_button_enabled(frame.img, target) is not True:
        return None
    if name == _NORMAL:
        if opening._finals_start(frame) or opening.nav.find(frame, _INDICATOR) is None:
            raise ValueError('HIF 开局：未确认开始页面，未提交 AP。')
        opposite = '2' if mode == 'qualify' else '4'
        for text in frame.texts:
            if text.rect.center.y < 90 and re.match(opposite + r'\.?開始確認', re.sub(
                    r'\s', '', unicodedata.normalize('NFKC', text.text))):
                raise ValueError('HIF 开局：确认页与当前阶段不符，未提交 AP。')
    elif mode != 'main':
        raise ValueError('HIF 开局：仅本战允许使用本战开局按钮。')
    verify_start_items(frame, mode, formation)
    if mode == 'main' and not _matches_memory(frame, memory):
        raise ValueError('HIF 开局：当前帧未能再次核对选拔回忆，未提交 AP。')
    return tuple(target.rect.center), _package_price(frame, cost)


def _package_start(rt, mode, name, formation, cost, memory, preflight, verify_idol, commit):
    """One guarded submission. Observe solver warm-up and slow UI changes without another dispatch."""
    from .hif_preselect import _shot

    opening = hiro_module('runtime.opening')
    blocked = hiro_module('runtime.loop').ResumeBlocked

    def evidence(frame):
        try:
            return _package_evidence(frame, mode, name, formation, cost, memory)
        except ValueError as error:
            raise blocked(str(error)) from error

    limit = rt.clock() + opening.STEP_TIMEOUT
    while rt.clock() < limit:
        observed = evidence(_shot(rt))
        if observed is not None:
            break
        rt.sleep(.4)
    else:
        raise blocked('HIF 开局：未找到可用的开始按钮，未提交 AP。')
    try:
        preflight()
    except ValueError as error:
        raise blocked(str(error)) from error
    # Preflight can run model checks for several seconds. Never pay from the old frame.
    fresh = _shot(rt)
    sequence = rt.raw_device.sequence
    if evidence(fresh) != observed:
        raise blocked('HIF 开局：核对后画面发生变化，未提交 AP。')
    point, price = observed
    sent = False

    def dispatch(x, y):
        nonlocal sent
        frame = rt.screen.frame
        if (sent or (x, y) != point or frame is None
                or frame is fresh and rt.raw_device.sequence != sequence
                or frame is not fresh and (frame.t <= fresh.t or rt.raw_device.sequence <= sequence or evidence(frame) != observed)
                or rt.screen.frame is not frame or not 0 <= rt.clock() - frame.t <= 3):
            raise blocked('HIF 开局：点击前画面失效，未提交 AP。')
        try:
            confirmed_idol = verify_idol(frame) if verify_idol is not None else None
        except ValueError as error:
            raise blocked(str(error)) from error
        rt.checkpoint()
        if rt.screen.frame is not frame or not 0 <= rt.clock() - frame.t <= 3:
            raise blocked('HIF 开局：复核后画面失效，未提交 AP。')
        sent = True
        return commit(x, y, price, confirmed_idol)

    with _replace(rt.raw_device, 'tap', dispatch):
        rt.device.tap(*point)
    if not sent:
        raise blocked('HIF 开局：未获得开局回执，已停止。')

    # Hiro normally retaps after a short delay. That is never safe after a paid SDK call.
    clear = 0
    deadline = rt.clock() + opening.STEP_TIMEOUT
    while rt.clock() < deadline:
        rt.sleep(.4)
        frame = _shot(rt)
        if opening.nav.find(frame, 'Produce.TextAPInsufficient') is not None or opening.nav.at_home(frame):
            raise blocked('HIF 开局：已发送一次开始请求，出现体力提示或首页，未重复提交。')
        pending = (not frame.has_dialog and
                   (_unique_start(frame, name) is not None or opening.nav.find(frame, _INDICATOR) is not None))
        clear = 0 if pending else clear + 1
        if clear == 2:
            break
    else:
        raise blocked('HIF 开局：已发送一次开始请求，未能确认转场，不再补点。请核对实际 AP 和存档。')
    if name == _FINALS:
        return True
    # Keep Hiro's settings handling. Scope the extra skip taps to its own visible prompt,
    # never an unrelated confirmation appearing during the transition.
    skip = 'Produce.RadioTextSkipCommu'
    chosen = False
    deadline = rt.clock() + opening.START_SKIP_S
    while rt.clock() < deadline:
        frame, handled = rt.tick()
        if handled is None and _unique_start(frame, _NORMAL) is None:
            radio = opening.nav.find(frame, skip)
            if radio is not None:
                if not chosen:
                    opening.nav.tap_match(rt, radio)
                    chosen = True
                elif (confirm := opening.nav.find(frame, 'Common.ButtonConfirmNoIcon')) is not None:
                    opening.nav.tap_match(rt, confirm)
                    break
        rt.sleep(.3)


class HiroOpening:
    """One charged start per segment, with the observed quote and Maa job ID."""

    def __init__(self, *, costs, persist, refill):
        self.costs, self.persist, self.refill = costs, persist, refill
        self.starts = {}

    def enter(self, rt, mode, *, skin, difficulty=None, memory=(), formation=None, setup=None,
              verify_idol=None, select_memory=None, before_start=None, package_mode=False):
        opening = hiro_module('runtime.opening')
        nav = hiro_module('runtime.nav')
        blocked = hiro_module('runtime.loop').ResumeBlocked
        point = rt.raw_device.tap
        find, finals_button = nav.find, opening._finals_button
        enter_produce = opening.enter_produce
        charge_target = None
        if package_mode:
            if mode not in ('qualify', 'main') or not callable(before_start):
                raise blocked('HIF 开局：缺少开局核验。')
            if mode in self.starts:
                raise blocked('HIF 开局：本段已有开局请求，不会重复提交。')
            if mode == 'main' and (not isinstance(memory, (tuple, list)) or len(memory) != 3
                                   or not all(re.fullmatch('[0-9]{3,4}', str(value)) for value in memory)
                                   or (self.starts.get('qualify') or {}).get('sdk_success') is not True):
                raise blocked('HIF 开局：缺少选拔开局回执或选拔回忆，未提交本战 AP。')
            if type(self.costs.get(mode)) is not int or not 0 < self.costs[mode] <= 20:
                raise blocked('HIF 开局：本段体力价格超出范围。')

        def enter_from_current(runtime, *, new, **kwargs):
            if new and at_produce_scenario(runtime.screen.shot()):
                return 'new'
            return enter_produce(runtime, new=new, **kwargs)

        def find_button(frame, name, **kwargs):
            nonlocal charge_target
            match = _unique_start(frame, name) if package_mode and name == _NORMAL else find(frame, name, **kwargs)
            if match is not None and name == 'Produce.Step4.ButtonProduceStart':
                charge_target = tuple(match.rect.center)
            return match

        def find_finals_button(frame):
            nonlocal charge_target
            charge_target = finals_button(frame)
            return charge_target

        def tap(x, y):
            nonlocal charge_target
            if package_mode and 230 <= x <= 490 and 1030 <= y <= 1140:
                frame = rt.screen.frame
                if frame is not None and any(_unique_start(frame, key) for key in (_NORMAL, _FINALS)):
                    raise blocked('HIF 开局：未授权的开局页面点击，已停止。')
            if (x, y) != charge_target:
                return point(x, y)
            if package_mode:
                raise blocked('HIF 开局：未核验的开始请求，已停止。')
            current = rt.screen.frame
            finals = mode == 'main' and opening._finals_start(current)
            match = None if finals else find(current, 'Produce.Step4.ButtonProduceStart')
            target = finals_button(current) if finals else (tuple(match.rect.center) if match else None)
            if (x, y) != target:
                raise blocked('The AP start button changed before dispatch')
            if mode in self.starts:
                raise blocked('The charged start was already submitted')
            try:
                confirmed_idol = verify_idol(current) if verify_idol is not None else None
                quote = start_ap_quote(current, self.costs[mode])
                if before_start is not None:
                    before_start()
            except ValueError as error:
                raise blocked(str(error)) from error
            return commit(x, y, quote, confirmed_idol)

        def commit(x, y, quote, confirmed_idol):
            nonlocal charge_target
            if mode in self.starts:
                raise blocked('The charged start was already submitted')
            frame = rt.screen.frame
            receipt = dict(quoted_ap=quote, sdk_success=None, job_id=None)
            if confirmed_idol is not None:
                receipt['confirmed_idol'] = confirmed_idol
            self.starts[mode] = receipt
            self.persist(self.starts)
            if package_mode:
                rt.checkpoint()
            if package_mode and (rt.screen.frame is not frame or not 0 <= rt.clock() - frame.t <= 3):
                raise blocked('HIF 开局：保存记录后画面失效，未提交 AP。')
            job = point(x, y)
            if package_mode and (type(job) is not int or job <= 0):
                raise blocked('HIF 开局：开始请求未获得有效回执，请核对实际进度。')
            receipt.update(job_id=job, sdk_success=True)
            self.persist(self.starts)
            charge_target = None
            return receipt['job_id']

        def stop_refill(*args, **kwargs):
            raise blocked('AP drink is disabled in the Produce task')

        prepare = dict(formation or {}, idol=skin)
        with ExitStack() as scope:
            scope.enter_context(_replace(rt.raw_device, 'tap', tap))
            scope.enter_context(_replace(nav, 'find', find_button))
            scope.enter_context(_replace(opening, '_finals_button', find_finals_button))
            if package_mode:
                from .hif_preselect import set_start_item

                original_checkbox = opening._set_checkbox

                def checkbox(runtime, name, want):
                    if runtime is not rt:
                        raise blocked('HIF 开局：本次任务发生变化。')
                    return set_start_item(rt, mode, name, want, original_checkbox)

                def start_once(runtime, *, name=_NORMAL):
                    if runtime is not rt:
                        raise blocked('HIF 开局：本次任务发生变化。')
                    return _package_start(rt, mode, name, formation or {}, self.costs[mode], memory, before_start, verify_idol, commit)

                scope.enter_context(_replace(opening, '_set_checkbox', checkbox))
                scope.enter_context(_replace(opening, 'start', start_once))
                scope.enter_context(_replace(opening, '_press_finals_start', lambda runtime: start_once(runtime, name=_FINALS)))
            if mode in ('hajime', 'nia'):
                scope.enter_context(_replace(opening, 'enter_produce', enter_from_current))
            if mode == 'qualify' and 'main' not in self.costs:
                choose_mode = opening.choose_mode

                def choose_qualifier(runtime, segment, **kwargs):
                    return choose_mode(runtime, segment, **dict(kwargs, extra_ap=0))

                scope.enter_context(_replace(opening, 'choose_mode', choose_qualifier))
            if not self.refill:
                scope.enter_context(_replace(hiro_module('loop.ap_refill'), 'refill', stop_refill))
            if setup is not None:
                plan = scope.enter_context(setup(rt))
                if plan is not None:
                    prepare = (dict(prepare, plan=plan) if mode == 'main'
                               else formation_opening_options(prepare, plan))
            if mode == 'main':
                if select_memory is not None:
                    check_main_memory = opening.check_main_memory

                    def choose_memory(runtime, expected):
                        check_main_memory(runtime, expected)
                        select_memory(runtime)

                    scope.enter_context(_replace(opening, 'check_main_memory', choose_memory))
                opening.new_produce(rt, mode, expect_memory=memory, **prepare)
                if verify_idol is not None and mode not in self.starts:
                    raise blocked('已有本战在培育中，请使用「继续存档」。')
            elif mode == 'qualify':
                opening.new_produce(rt, mode, **prepare)
            else:
                hiro_module('runtime.' + ('hajime' if mode == 'hajime' else 'nia_sample')).new_produce(
                    rt, difficulty, **prepare)
            if package_mode and (self.starts.get(mode) or {}).get('sdk_success') is not True:
                raise blocked('HIF 开局：没有成功的开始回执，不进入育成操作。')
