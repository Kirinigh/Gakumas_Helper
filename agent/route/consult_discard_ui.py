"""One guarded, non-retrying CONSULT action using the active Maa controller."""

from .consult_discard import game_day, read_snapshot, validate_proposal, validate_discard_receipt
from .consult_discard_ocr import detail_button, confirm_button


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _held(image, stock):
    """Physical slots only. A missing/unknown icon is not proof of an empty space."""
    from agent.production.vision import items
    slots = items.read_drink_slots(image)
    _check(len(slots) == len(items.DRINK_CENTERS), '饮料栏格数变化')
    for i, row in enumerate(slots):
        if row['slot'] != i or row['state'] == 'unknown':
            return None
        if i >= len(stock):
            if row['state'] != 'empty' or row.get('drink_id') is not None:
                return None
        elif row['state'] != 'drink' or stock[i] != row.get('drink_id'):
            return None
    return slots


def _button(frame, name, reader):
    # With a confirmation over an older details panel, Hiro identifies the
    # foreground sheet by its lowest orange header band with white lettering.
    from agent.production.vision import ocr as vision_ocr
    from agent.production.vision import pages as vision_pages

    if not frame.has_dialog:
        return None
    band = vision_pages.dialog_header(frame.img)
    if not band:
        return None
    top = max(0, band[0] - 8)
    texts = vision_ocr.screen_texts(frame.img, (0, top, 720, 1280-top))
    point = reader([(r.text, r.conf, tuple(r.rect)) for r in texts], name, band=band)
    return (point, name) if point else None


def _affordable(image, shelf, pp):
    """A guessed SALE price must not be the reason for destroying an owned drink."""
    from agent.production.vision import ocr as vision_ocr
    from agent.production.vision import shop
    for row in shelf[4:]:
        if row['purchased'] or row['price'] > pp:
            continue
        regular = shop.expected_price(row, False)
        if regular is None:
            continue
        if regular <= pp:
            return True  # Even the undiscounted price fits.
        # Hiro may repair an unreadable number using the item's rarity.
        # When the discount is necessary, require the actual digits as well.
        price = row['price']
        if not row.get('sale') or shop.expected_price(row, True) != price:
            continue
        left = shop.COLS[row['index'] - 4]
        y, end = shop.PRICE_BAND[shop.DRINK_Y]
        labels = vision_ocr.screen_texts(image, (left, y, shop.CELL, end-y), scale=3)
        digits = ''.join(ch for item in sorted(labels, key=lambda item: item.rect[0]) for ch in item.text if ch.isdecimal())
        if (digits in (str(price), f'{regular}{price}') and all(item.conf >= .95 for item in labels)):
            return True
    return False


class _Discard:
    def __init__(self, rt, advisor, action, fields):
        self.rt, self.advisor = rt, advisor
        self.before, self.slot = validate_proposal(advisor, action, fields)
        self.day = action.args['game_day']
        self.state = rt.session.state
        self.sequence = rt.raw_device.sequence
        self.receipt = dict(day=self.day, segment=advisor.segment, idol=advisor.idol, step=self.before['step'],
                            before=self.before, slot=self.slot, jobs=[], phase='in_flight', trace=advisor.run_trace)
        self.taps = []
        self.started = rt.clock()

    def _active(self):
        _check(self.day == game_day(), '咨询丢瓶已跨游戏日')
        state = self.rt.session.state
        _check(state is self.state and state.page.name == 'CONSULT' and self.advisor.shelf == 'CONSULT'
               and self.advisor.run_trace == self.receipt['trace'] and state.pending_page is None
               and state.produce.get('idol_card_id') in (None, self.advisor.idol)
               and self.advisor.segment == self.receipt['segment'] and self.advisor.idol == self.receipt['idol']
               and state.produce['mode'] == self.before['produce_id'] and state.produce['step'] == self.before['step'],
               '咨询丢瓶所属任务、偶像或日期已变化')

    def _observe(self, read, what):
        # Do not let the ordinary interrupt handler automatically close a P-drink
        # sheet. Each read owns a new frame; no repeated tap or last-known point.
        deadline = self.rt.clock() + 8
        for _ in range(24):
            self.rt.checkpoint()
            self._active()
            if self.rt.clock() >= deadline:
                break
            frame = self.rt.screen.shot()
            sequence = self.rt.raw_device.sequence
            _check(sequence > self.sequence and frame.img.shape[:2] == (1280, 720), '咨询丢瓶未收到新竖屏画面')
            self.sequence = sequence
            current = read(frame)
            if current is not None and self.rt.clock() < deadline:
                return frame, current
            self.rt.sleep(.2)
        raise ValueError(f'无法核对{what}，未重复点击')

    def _shelf(self, frame, *, after=False):
        from agent.production.vision import extract as vision_extract
        from agent.production.produce import shop as produce_shop

        image = frame.img
        if (frame.has_dialog or self.rt.classify(image).name != 'CONSULT'
                or not produce_shop.consult_idle(image)):
            return None
        seen = vision_extract._consult(image)
        # One missing price is still "complete" to the ordinary shop reader.
        # Wait for the full evidence within the same observation deadline.
        if (not seen.get('complete') or any(seen.get(k) is None for k in ('drinks', 'produce_point', 'stamina', 'rerolls_left'))
                or any(not item.get('purchased') and (item.get('price') is None or not (item.get('card_id') or item.get('drink_id')))
                       for item in seen.get('shelf', ()))):
            return None
        obs = read_snapshot(seen, self.before['produce_id'], self.before['step'], self.before['drink_limit'])
        slots = _held(image, obs['drinks'])
        if slots is None:
            return None
        if after:
            if obs == self.before:
                return None  # A delayed closing animation is not a failed tap.
            validate_discard_receipt(self.before, obs, self.slot)
            return None, obs  # observation only, never used as a tap
        _check(obs == self.before, '咨询丢瓶前库存、P 点或货架发生变化')
        if not _affordable(image, seen['shelf'], obs['pp']):
            return None
        item = slots[self.slot]
        center = tuple(item['center'])
        from agent.production.vision import items
        x, y = items.DRINK_CENTERS[self.slot]
        _check(center in {(x, y + dy) for dy in items.DRINK_ROWS_DY}, '底栏目标瓶位不一致')
        name = item.get('name')
        _check(isinstance(name, str) and name.strip(), '底栏目标饮料名称不明')
        return center, name

    def _tap(self, read, what):
        frame, target = self._observe(read, what)
        point, identity = target
        raw = self.rt.raw_device
        jobs = self.receipt['jobs']
        prior = len(jobs)
        attempted = False

        def capture(x, y, *, dispatch):
            from agent.production.runtime import guard as runtime_guard

            nonlocal attempted
            # GuardedDevice may refresh an aging frame while checking dangerous
            # words. The *new* frame must justify the same point and identity.
            self._active()
            _check(not attempted and (x, y) == point and len(jobs) == prior, '咨询丢瓶重复或偏移输入')
            current = self.rt.screen.frame
            if current is not frame:
                _check(raw.sequence > self.sequence and current.img.shape[:2] == (1280, 720), '安全检查后画面失效')
                # Only unchanged pixels retain the evidence of the observed target.
                import numpy as np

                same = (isinstance(current.img, np.ndarray) and not np.shares_memory(current.img, frame.img)
                        and np.array_equal(current.img, frame.img))
                _check(same or read(current) == target, '安全检查后咨询丢瓶目标发生变化')
                self.sequence = raw.sequence
            _check(self.rt.screen.frame is current and self.sequence == raw.sequence, '点击前读取的画面已过期')
            self._active()
            _check(0 <= self.rt.clock() - current.t <= runtime_guard.FRESH_S, '点击前确认画面已过期')
            attempted = True
            receipt = dispatch(x, y)
            _check(type(receipt) is int and receipt > 0 and receipt not in jobs, '咨询丢瓶缺少唯一输入回执')
            jobs.append(receipt)
            self.taps.append([x, y])
            return receipt

        if not prior:
            self.advisor.details['consult_discard'] = self.receipt
            self.advisor.save(flush=True)
        try:
            self.rt.device.tap_with_receipt(*point, capture)
            _check(len(jobs) == prior + 1, '未确认咨询丢瓶输入')
        finally:
            # Only a proven pre-dispatch rejection can clear the pending marker.
            # A timeout/exception *inside* send might already have changed the game.
            if not prior and not attempted:
                self.advisor.details.pop('consult_discard')
                self.advisor.save(flush=True)
        self.advisor.save(flush=True)
        return identity

    def execute(self, action):
        from agent.production import contracts

        advisor = self.advisor
        _check('consult_discard' not in advisor.details and callable(advisor.persist) and advisor.run_trace,
               '咨询丢瓶有未决操作或无法保存回执')
        self._active()
        name = self._tap(self._shelf, '咨询货架与持有饮料')

        self._tap(lambda frame: _button(frame, name, detail_button), '饮料详情与捨てる按钮')
        self._tap(lambda frame: _button(frame, name, confirm_button), '廃棄確認与饮料名称')
        try:
            self._observe(lambda frame: self._shelf(frame, after=True), '丢弃后的库存与货架')
        except ValueError as error:
            # A closed dialog returns control to the ordinary shop loop.
            # Keep all three jobs and exclude another discard until resolved.
            from agent.production.produce import shop

            self._active()
            frame = self.rt.screen.frame
            if frame.has_dialog or self.rt.classify(frame.img).name != 'CONSULT' or not shop.consult_idle(frame.img):
                raise
            return contracts.ExecutionResult(action=action, ok=False, taps=self.taps, page_before='CONSULT',
                                             page_after='CONSULT', seconds=self.rt.clock() - self.started, error=str(error))
        self._active()
        self.receipt['phase'] = 'verified'
        advisor.save(flush=True)
        return contracts.ExecutionResult(action=action, ok=True, taps=self.taps, page_before='CONSULT',
                                         page_after='CONSULT', seconds=self.rt.clock() - self.started)


def wrap_execute(rt, advisor, original):
    """The caller applies Hiro's one-shot planned-action check *outside* this dispatch."""
    def execute(action, fields, **kwargs):
        if action.kind.value != 'DiscardDrink':
            return original(action, fields, **kwargs)
        try:
            return _Discard(rt, advisor, action, fields).execute(action)
        except Exception as exc:
            # An open confirmation or missing input receipt cannot be retried as an ordinary purchase.
            advisor.blocked('CONSULT', f'主动丢瓶已暂停，请核对持有栏：{exc}')
            raise
    return execute
