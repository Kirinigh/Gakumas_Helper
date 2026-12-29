"""Bind each cultivation opening to its Maa task and actual AP receipt."""

import re
import unicodedata
from itertools import pairwise, combinations
from contextlib import ExitStack

from agent.production.vision import ocr
from agent.production.runtime import opening
from agent.production.loop.errors import ResumeBlocked
from agent.production.runtime.opening import at_produce_scenario as at_produce_scenario


def start_ap_quote(frame, cost):
    """The displayed price is evidence, not a prerequisite for starting a segment."""
    prices = _price_on_button(frame.texts)
    if not prices and hasattr(getattr(frame, 'img', None), 'shape'):
        prices = _price_on_button(ocr.screen_texts(frame.img, (150, 1035, 420, 155)))
    if len(prices) != 1:
        return None
    before, after = prices[0]
    if type(cost) is int and before - after > cost:
        raise ValueError('当前开始按钮显示的 AP 超过所选剧本费用。')
    if before < after:
        return None
    return dict(before=before, after=after, cost=before - after)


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
        if not (175 <= x <= 545 and 1035 <= y <= 1190):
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


class HiroOpening:
    """One charged start per segment, with the observed quote and Maa job ID."""

    def __init__(self, *, costs, persist, refill):
        self.costs, self.persist, self.refill = costs, persist, refill
        self.starts = {}

    def enter(self, rt, mode, *, skin, difficulty=None, memory=(), formation=None, setup=None,
              verify_idol=None, select_memory=None, formation_ready=None):
        if mode in self.starts:
            raise ResumeBlocked('The charged start was already submitted')
        context = getattr(rt.raw_device, 'context', None)

        def target(frame):
            if mode == 'main' and opening._finals_start(frame):
                return opening._finals_button(frame)
            button = opening.start_button(frame)
            return button.rect.center if button else None

        def charge(x, y, *, dispatch):
            if mode in self.starts:
                raise ResumeBlocked('The charged start was already submitted')
            current = rt.screen.frame
            if (x, y) != target(current):
                raise ResumeBlocked('The AP start button changed before dispatch')
            if opening.nav.find(current, 'Produce.TextAPInsufficient') is not None:
                raise ResumeBlocked('体力不足，未提交开始请求。')
            try:
                confirmed_idol = verify_idol(current) if verify_idol is not None else None
                quote = start_ap_quote(current, self.costs.get(mode))
            except ValueError as error:
                raise ResumeBlocked(str(error)) from error
            receipt = dict(quoted_ap=quote, sdk_success=None, job_id=None)
            if confirmed_idol is not None:
                receipt['confirmed_idol'] = confirmed_idol
            self.starts[mode] = receipt
            self.persist(self.starts)
            if hasattr(rt, 'checkpoint'):
                rt.checkpoint()
            if rt.screen.frame is not current and target(rt.screen.frame) != (x, y):
                raise ResumeBlocked('The AP start button changed before dispatch')
            job_id = dispatch(x, y)
            if type(job_id) is not int or job_id <= 0:
                raise ResumeBlocked('培育开始动作已提交，未收到有效的 Maa 回执。')
            receipt.update(job_id=job_id, sdk_success=True)
            self.persist(self.starts)
            return job_id

        def check_plain_tap(x, y):
            # A fading Next can reveal a paid button. Only the live button matters.
            current = rt.screen.frame
            for button in (opening.start_button(current), opening.nav.find(current, opening.FINALS_START_BUTTON)):
                if button and button.rect.x1 <= x < button.rect.x2 and button.rect.y1 <= y < button.rect.y2:
                    raise ResumeBlocked('未授权的普通点击落在付费开局按钮，已停止。')

        prepare = dict(formation or {}, idol=skin)
        refill = self.refill(mode) if callable(self.refill) else None
        with opening.bind(charge=charge, refill=refill, formation_ready=formation_ready), ExitStack() as scope:
            if (bind := getattr(getattr(rt, 'device', None), 'check_plain_taps', None)) is not None:
                scope.enter_context(bind(check_plain_tap))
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
