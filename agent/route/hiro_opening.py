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


class HiroOpening:
    """One charged start per segment, with the observed quote and Maa job ID."""

    def __init__(self, *, costs, persist, refill):
        self.costs, self.persist, self.refill = costs, persist, refill
        self.starts = {}

    def enter(self, rt, mode, *, skin, difficulty=None, memory=(), formation=None, setup=None,
              verify_idol=None, select_memory=None, before_start=None):
        opening = hiro_module('runtime.opening')
        nav = hiro_module('runtime.nav')
        blocked = hiro_module('runtime.loop').ResumeBlocked
        point = rt.raw_device.tap
        find, finals_button = nav.find, opening._finals_button
        enter_produce = opening.enter_produce
        charge_target = None

        def enter_from_current(runtime, *, new, **kwargs):
            if new and at_produce_scenario(runtime.screen.shot()):
                return 'new'
            return enter_produce(runtime, new=new, **kwargs)

        def find_button(frame, name, **kwargs):
            nonlocal charge_target
            match = find(frame, name, **kwargs)
            if match is not None and name == 'Produce.Step4.ButtonProduceStart':
                charge_target = tuple(match.rect.center)
            return match

        def find_finals_button(frame):
            nonlocal charge_target
            charge_target = finals_button(frame)
            return charge_target

        def tap(x, y):
            nonlocal charge_target
            if (x, y) != charge_target:
                return point(x, y)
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
            receipt = dict(quoted_ap=quote, sdk_success=None, job_id=None)
            if confirmed_idol is not None:
                receipt['confirmed_idol'] = confirmed_idol
            self.starts[mode] = receipt
            self.persist(self.starts)
            receipt.update(job_id=point(x, y), sdk_success=True)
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
