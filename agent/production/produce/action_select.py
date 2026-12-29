"""培育日程操作。模板与等待时间参考 matto49/hiro-gakumas-hero df0d2ae9
produce/action_select.py (AGPL-3.0-or-later)，KAA 动作由来 GPL-3.0。
"""

from agent.production.devices.active import clock as now
from agent.production.devices.active import sleep, device
from agent.production.vision.ui_templates import tpl

from . import ops

REST_TIMEOUT = DISAPPEAR_TIMEOUT = 10.


def _await(check, timeout, interval, clock):
    return ops.observe(lambda frame: 'observed' if check(frame) else None, timeout, shoot=device.screenshot,
                       clock=clock, sleep=sleep, interval=interval)


def _rest(clock):
    confirm = tpl('InProduce.RestConfirmBtn')
    deadline = clock() + REST_TIMEOUT
    while True:
        frame = ops.read_frame(device.screenshot)
        if confirm.exists(frame):
            break
        rest = tpl('InProduce.Rest').find(frame)
        if rest is not None:
            ops.dispatch(device.click, rest.center)
        if clock() >= deadline:
            raise TimeoutError('尚未观察到休息确认框')
        sleep(.5)

    deadline = clock() + REST_TIMEOUT
    # 切入确认步骤时重新取当前位置，避免沿用已经消失的按钮。
    while (button := confirm.find(ops.read_frame(device.screenshot))) is not None:
        ops.dispatch(device.click, button.center)
        if clock() >= deadline:
            raise TimeoutError('休息确认框仍显示')
        sleep(.5)


def action_commit(button, *, clock=now):
    if button.option == 'rest':
        return _rest(clock)
    # 首击可能只显示 SELECT。三次同点输入属于同一项日程，完成后才等按钮消失。
    point = button.rect.center
    for _ in range(3):
        ops.dispatch(device.click, point)
        sleep(.3)
    if not button.template:
        sleep(.8)
        return
    marker = tpl(button.template)
    if not _await(lambda img: not marker.exists(img), DISAPPEAR_TIMEOUT, .2, clock).changed:
        raise TimeoutError(f'{button.label} 已派发，按钮仍显示')
