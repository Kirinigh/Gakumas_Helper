"""Bind each cultivation opening to its Maa task and actual AP receipt."""

import re
import unicodedata
from itertools import pairwise, combinations
from contextlib import ExitStack

from agent.production.vision import ocr
from agent.production.vision import ui_templates as ui
from agent.production.runtime import opening
from agent.production.loop.errors import ResumeBlocked
from agent.production.runtime.opening import at_produce_scenario as at_produce_scenario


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
        prices = _ap_prices(ocr.screen_texts(frame.img, (0, 1035, frame.img.shape[1], 155)))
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
            if kind not in plan:
                continue
            number = plan[kind].get('set')
            if type(number) is not int or not 1 <= number <= 20:
                raise ValueError(f'{kind} 自动编成未提供可用的套组编号。')
            options[f'{kind}_set'] = number
        if (attribute := plan.get('main_attr')) is not None:
            options.update(main_attr=attribute, rental_attr=attribute)
    return options


def _memory_columns(frame, expected, context=None):
    """Read the selected memory in attribute order, on the same frame as the confirmation."""
    from .prestart_memory import _CONFIRM_COLUMNS, _number, read_confirm_memory

    # Preserve the column reader's own region. A second read of the same
    # number must not turn a known (possibly wrong) column into a missing one.
    rows = []
    for left, right in _CONFIRM_COLUMNS:
        hits = {(value, row.rect): row.text for row in frame.texts if hasattr(row.rect, 'xywh')
                and left <= row.rect.center.x < right and 475 <= row.rect.center.y < 510
                and (value := _number(row.text)) is not None}
        for value, rect in _physical_readings(hits):
            rows.append(dict(text=hits[value, rect], box=rect.xywh))
    stats = read_confirm_memory(None, frame.img, rows)
    if context is not None and stats != tuple(map(int, expected)):
        # The rightmost number can lose its last digit in whole-screen OCR (1591 → 159).
        stats = read_confirm_memory(context, frame.img, rows)
    return stats


def _check_memory_columns(frame, expected, context=None):
    from .prestart_memory import memory_stats_match

    stats = _memory_columns(frame, expected, context)
    # The memory selector handles joined or missing columns with its own OCR.
    if stats and not memory_stats_match(expected, stats, confirm=True):
        raise ValueError('本战确认页的选拔回忆属性与本局选拔结果不一致。')


_NORMAL = 'Produce.Step4.ButtonProduceStart'
_FINALS = opening.FINALS_START_BUTTON
_INDICATOR = 'Produce.TextStepIndicator4Or2'
_START_REGION = (238, 1048, 247, 60)  # ±12 px about the 223x36 DMM label, never change the pack threshold.


def _unique_start(frame, name):
    hits = ui.tpl(name).find_all(frame.img, region=_START_REGION if name == _NORMAL else None)
    return hits[0] if len(hits) == 1 else None


def _physical_readings(hits):
    """Only coalesce identical readings when every box covers every centre."""
    from agent.live_decision.live_core.choices import covers_point

    groups = {}
    for value, rect in hits:
        groups.setdefault(value, []).append(rect)
    for value, rects in groups.items():
        if len(rects) > 1 and all(covers_point(r.xywh, peer.center) for r in rects for peer in rects):
            yield value, rects[0]
        else:
            for rect in rects:
                yield value, rect


def _price_on_button(rows):
    """Join only horizontally adjacent fragments on the same AP line, retaining the arrow."""
    hits = []
    for row in rows:
        x, y = row.rect.center
        if not (175 <= x <= 545 and 1035 <= y <= 1190 and .8 <= row.conf <= 1):
            continue
        token = ''.join(unicodedata.normalize('NFKC', row.text).split()).upper()
        if re.fullmatch(r'(?:AP)?[0-9→]+', token):
            hits.append((token, row.rect))
    # A complete read may overlap two or three fragments. It must neither
    # split their line nor hide a different price underneath.
    hits.sort(key=lambda item: item[1].x1)
    prices = []
    for size in (1, 2, 3):
        for parts in combinations(hits, size):
            tokens, boxes = zip(*parts)
            left, right = boxes[0].x1, boxes[-1].x2
            y = boxes[0].center.y
            if left < 150 or right > 570 or any(abs(b.center.y - y) > 8 for b in boxes):
                continue
            if any(not -2 <= b.x1 - a.x2 <= 18 for a, b in pairwise(boxes)):
                continue
            # Never skip a separate digit or arrow between two fragments.
            if any(a.x2 <= r.x1 and r.x2 <= b.x1 and abs(r.center.y - y) <= 8
                   for a, b in pairwise(boxes) for _, r in hits):
                continue
            match = re.fullmatch(r'(?:AP)?([0-9]{1,3})→([0-9]{1,3})', ''.join(tokens))
            if match:
                rect = ocr.Box(left, min(b.y1 for b in boxes), right, max(b.y2 for b in boxes))
                prices.append((tuple(map(int, match.groups())), rect))
    return [price for price, _ in _physical_readings(prices)]


def _package_price(frame, cost):
    full = _ap_prices(frame.texts)
    prices = _price_on_button(frame.texts)
    if not prices:
        prices = _price_on_button(ocr.screen_texts(frame.img, (150, 1035, 420, 155)))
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
            hits = ((n, row.rect) for row in rows if left <= row.rect.center.x < right
                    and 470 <= row.rect.center.y <= 520 and .8 <= row.conf <= 1 and (n := _number(row.text)) is not None)
            return [number for number, _ in _physical_readings(hits)]

        values = read(frame.texts)
        if not values:
            values = read(ocr.screen_texts(frame.img, (left, 475, right - left, 35), scale=3.))
        if values != [int(value)]:
            return False
    return True


def _package_evidence(frame, mode, name, formation, cost, memory):
    """Validate the actual visible charge screen. Return no button while the page is arriving."""
    from .hif_preselect import verify_start_items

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


    def evidence(frame):
        try:
            return _package_evidence(frame, mode, name, formation, cost, memory)
        except ValueError as error:
            raise ResumeBlocked(str(error)) from error

    limit = rt.clock() + opening.STEP_TIMEOUT
    while rt.clock() < limit:
        observed = evidence(_shot(rt))
        if observed is not None:
            break
        rt.sleep(.4)
    else:
        raise ResumeBlocked('HIF 开局：未找到可用的开始按钮，未提交 AP。')
    try:
        preflight()
    except ValueError as error:
        raise ResumeBlocked(str(error)) from error
    # Preflight can run model checks for several seconds. Never pay from the old frame.
    fresh = _shot(rt)
    sequence = rt.raw_device.sequence
    if evidence(fresh) != observed:
        raise ResumeBlocked('HIF 开局：核对后画面发生变化，未提交 AP。')
    point, price = observed
    sent = False

    def submit(x, y, *, dispatch):
        nonlocal sent
        frame = rt.screen.frame
        if (sent or (x, y) != point or frame is None
                or frame is fresh and rt.raw_device.sequence != sequence
                or frame is not fresh and (frame.t <= fresh.t or rt.raw_device.sequence <= sequence or evidence(frame) != observed)
                or rt.screen.frame is not frame or not 0 <= rt.clock() - frame.t <= 3):
            raise ResumeBlocked('HIF 开局：点击前画面失效，未提交 AP。')
        try:
            confirmed_idol = verify_idol(frame) if verify_idol is not None else None
        except ValueError as error:
            raise ResumeBlocked(str(error)) from error
        rt.checkpoint()
        if rt.screen.frame is not frame or not 0 <= rt.clock() - frame.t <= 3:
            raise ResumeBlocked('HIF 开局：复核后画面失效，未提交 AP。')
        sent = True
        return commit(x, y, price, confirmed_idol, dispatch)

    with opening.bind(charge=submit):
        opening._charge(rt, point)
    if not sent:
        raise ResumeBlocked('HIF 开局：未获得开局回执，已停止。')

    # Hiro normally retaps after a short delay. That is never safe after a paid SDK call.
    clear = 0
    deadline = rt.clock() + opening.STEP_TIMEOUT
    while rt.clock() < deadline:
        rt.sleep(.4)
        frame = _shot(rt)
        if opening.nav.find(frame, 'Produce.TextAPInsufficient') is not None or opening.nav.at_home(frame):
            raise ResumeBlocked('HIF 开局：已发送一次开始请求，出现体力提示或首页，未重复提交。')
        pending = (not frame.has_dialog and
                   (_unique_start(frame, name) is not None or opening.nav.find(frame, _INDICATOR) is not None))
        clear = 0 if pending else clear + 1
        if clear == 2:
            break
    else:
        raise ResumeBlocked('HIF 开局：已发送一次开始请求，未能确认转场，不再补点。请核对实际 AP 和存档。')


class HiroOpening:
    """One charged start per segment, with the observed quote and Maa job ID."""

    def __init__(self, *, costs, persist, refill):
        self.costs, self.persist, self.refill = costs, persist, refill
        self.starts = {}

    def enter(self, rt, mode, *, skin, difficulty=None, memory=(), formation=None, setup=None,
               verify_idol=None, select_memory=None, before_start=None, package_mode=False):
        context = getattr(rt.raw_device, 'context', None)

        if package_mode:
            if mode not in ('qualify', 'main') or not callable(before_start):
                raise ResumeBlocked('HIF 开局：缺少开局核验。')
            if mode in self.starts:
                raise ResumeBlocked('HIF 开局：本段已有开局请求，不会重复提交。')
            if mode == 'main' and (not isinstance(memory, (tuple, list)) or len(memory) != 3
                                   or not all(re.fullmatch('[0-9]{3,4}', str(value)) for value in memory)
                                   or (self.starts.get('qualify') or {}).get('sdk_success') is not True):
                raise ResumeBlocked('HIF 开局：缺少选拔开局回执或选拔回忆，未提交本战 AP。')
            if type(self.costs.get(mode)) is not int or not 0 < self.costs[mode] <= 20:
                raise ResumeBlocked('HIF 开局：本段体力价格超出范围。')

        def charge(x, y, *, dispatch):
            if package_mode:
                raise ResumeBlocked('HIF 开局：未核验的开始请求，已停止。')
            # The guarded device may have refreshed a stale frame. Recheck the
            # actual button, price and selected identity on that same frame.
            current = rt.screen.frame
            finals = mode == 'main' and opening._finals_start(current)
            match = None if finals else opening.nav.find(current, 'Produce.Step4.ButtonProduceStart')
            target = opening._finals_button(current) if finals else (tuple(match.rect.center) if match else None)
            if (x, y) != target:
                raise ResumeBlocked('The AP start button changed before dispatch')
            if mode in self.starts:
                raise ResumeBlocked('The charged start was already submitted')
            try:
                confirmed_idol = verify_idol(current) if verify_idol is not None else None
                if mode == 'main' and memory:
                    _check_memory_columns(current, memory, context)
                quote = start_ap_quote(current, self.costs[mode])
                if before_start is not None:
                    before_start()
            except ValueError as error:
                raise ResumeBlocked(str(error)) from error
            return commit(x, y, quote, confirmed_idol, dispatch)

        def commit(x, y, quote, confirmed_idol, dispatch):
            if mode in self.starts:
                raise ResumeBlocked('The charged start was already submitted')
            frame = rt.screen.frame
            receipt = dict(quoted_ap=quote, sdk_success=None, job_id=None)
            if confirmed_idol is not None:
                receipt['confirmed_idol'] = confirmed_idol
            self.starts[mode] = receipt
            self.persist(self.starts)
            if package_mode:
                rt.checkpoint()
                if rt.screen.frame is not frame or not 0 <= rt.clock() - frame.t <= 3:
                    raise ResumeBlocked('HIF 开局：保存记录后画面失效，未提交 AP。')
            job_id = dispatch(x, y)
            if type(job_id) is not int or job_id <= 0:
                if package_mode:
                    raise ResumeBlocked('HIF 开局：开始请求未获得有效回执，请核对实际进度。')
                raise ResumeBlocked('培育开始动作已提交，未收到有效的 Maa 回执。')
            receipt.update(job_id=job_id, sdk_success=True)
            self.persist(self.starts)
            return job_id

        prepare = dict(formation or {}, idol=skin)
        refill = self.refill(mode) if callable(self.refill) else None
        with opening.bind(charge=charge, refill=refill), ExitStack() as scope:
            if package_mode:
                from .hif_preselect import set_start_item

                def check_plain_tap(x, y):
                    # A fading Next button can expose Start at the same position.
                    # Only _charge uses tap_with_receipt, after checking the quote.
                    if 230 <= x <= 490 and 1030 <= y <= 1140:
                        frame = rt.screen.frame
                        if frame is not None and any(_unique_start(frame, key) for key in (_NORMAL, _FINALS)):
                            raise ResumeBlocked('HIF 开局：未授权的开局页面点击，已停止。')

                def checkbox(runtime, name, want):
                    if runtime is not rt:
                        raise ResumeBlocked('HIF 开局：本次任务发生变化。')
                    return set_start_item(rt, mode, name, want, opening._set_checkbox)

                def start_once(runtime, *, name):
                    if runtime is not rt:
                        raise ResumeBlocked('HIF 开局：本次任务发生变化。')
                    _package_start(rt, mode, name, formation or {}, self.costs[mode], memory,
                                   before_start, verify_idol, commit)

                scope.enter_context(rt.device.check_plain_taps(check_plain_tap))
                scope.enter_context(opening.bind(start_item=checkbox, checked_start=start_once))
            if setup is not None:
                plan = scope.enter_context(setup(rt))
                if plan is not None:
                    prepare = (dict(prepare, plan=plan) if mode == 'main'
                               else formation_opening_options(prepare, plan))
            if mode == 'main':
                if select_memory is not None or (memory and context is not None):
                    check_main_memory = opening.memory_check()

                    def choose_memory(runtime, expected):
                        # A complete column match already identifies the expected memory.
                        # Do not open the selector just because whole-screen OCR clipped it.
                        if (not expected or context is None or
                                _memory_columns(runtime.screen.frame, expected, context) != tuple(map(int, expected))):
                            check_main_memory(runtime, expected)
                        if select_memory is not None:
                            select_memory(runtime)

                    scope.enter_context(opening.bind(check_main_memory=choose_memory))
                prepare['expect_memory'] = memory
            elif mode == 'qualify':
                if 'main' not in self.costs:
                    prepare['extra_ap'] = 0
            else:
                prepare['difficulty'] = difficulty
            opening.new_produce(rt, mode, **prepare)
            if package_mode and (self.starts.get(mode) or {}).get('sdk_success') is not True:
                raise ResumeBlocked('HIF 开局：没有成功的开始回执，不进入育成操作。')
            if mode == 'main' and verify_idol is not None and mode not in self.starts:
                raise ResumeBlocked('已有本战在培育中，请使用「继续存档」。')
